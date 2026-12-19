"""The conversation history as the Messages API needs to see it again.

`serialize_block` turns a response's content blocks into the canonical
input shape stored in history and SQLite. `repaired` builds the
send-time view of that history, fixing the tool pairings a cancelled
turn left half-finished, so stored history stays verbatim.
`interrupted_results` builds the tool results that stand in for calls a
cancel cut short.
"""

from typing import Any, cast

from anthropic.types.beta import (
    BetaContentBlockParam,
    BetaMessageParam,
    BetaToolResultBlockParam,
    BetaUserMessageParam,
)


def _with_caller(
    serialized: BetaContentBlockParam, block: Any
) -> BetaContentBlockParam:
    """Carry a block's ``caller`` through serialization when it has one.

    With dynamic filtering, `web_search` runs inside `code_execution`,
    and each nested block's ``caller.tool_id`` points at that call.
    Without it the API reads the `code_execution` result as missing and
    rejects every later request in the session with a 400.
    """
    caller = getattr(block, "caller", None)
    if caller is None:
        return serialized
    dumped = caller.model_dump() if hasattr(caller, "model_dump") else caller
    merged = dict(cast(dict[str, Any], serialized))
    merged["caller"] = dumped
    return cast(BetaContentBlockParam, merged)


def serialize_block(block: Any) -> BetaContentBlockParam:
    """Serialize an assistant content block for replay in later turns.

    The streaming SDK attaches helper fields (e.g. ``parsed_output``) to
    text blocks that the Messages API rejects on input, so we emit only
    the canonical fields per block type.
    """
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        # Client tools carry `caller` only under programmatic tool calling
        # (`allowed_callers`), which Meeko doesn't enable yet. Kept so that
        # enabling it can't silently bring back the missing-`caller` 400.
        return _with_caller(
            {
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            },
            block,
        )
    if block.type == "server_tool_use":
        return _with_caller(
            {
                "type": "server_tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            },
            block,
        )
    if block.type == "web_search_tool_result":
        # `content` can be either a list of web_search_result blocks
        # (success) or a single error dict (e.g. max_uses_exceeded).
        # Preserve whichever the server sent — `encrypted_content` on
        # each result is required for citation continuity in later
        # turns.
        return _with_caller(
            {
                "type": "web_search_tool_result",
                "tool_use_id": block.tool_use_id,
                "content": _serialize_web_search_content(block.content),
            },
            block,
        )
    if block.type == "compaction":
        return {"type": "compaction", "content": block.content}
    # Unrecognized block type: pass the SDK's own dump through unchecked.
    return cast(BetaContentBlockParam, block.model_dump())


def _serialize_web_search_content(content: Any) -> Any:
    """Strip helper fields from web_search_tool_result.content so the
    Messages API accepts it as input on the next turn."""
    if isinstance(content, list):
        out: list[dict[str, Any]] = []
        for item in content:
            item_type = getattr(item, "type", None)
            if item_type == "web_search_result":
                out.append(
                    {
                        "type": "web_search_result",
                        "url": item.url,
                        "title": item.title,
                        "encrypted_content": item.encrypted_content,
                        "page_age": getattr(item, "page_age", None),
                    }
                )
            else:
                out.append(item.model_dump() if hasattr(item, "model_dump") else item)
        return out
    # Error shape: {"type": "web_search_tool_result_error", "error_code": ...}
    if hasattr(content, "model_dump"):
        return content.model_dump()
    return content


_INTERRUPTED_TOOL_RESULT = (
    "Not run: the turn was interrupted before this tool finished."
)
# Stand-in for an assistant message whose only content was a server
# tool call the server never finished. The API rejects empty content.
_INTERRUPTED_TEXT = "…"


def _tool_use_ids(content: object) -> list[str]:
    if not isinstance(content, list):
        return []
    return [
        b["id"] for b in content if isinstance(b, dict) and b.get("type") == "tool_use"
    ]


def _tool_result_ids(content: object) -> set[str]:
    if not isinstance(content, list):
        return set()
    return {
        b["tool_use_id"]
        for b in content
        if isinstance(b, dict) and b.get("type") == "tool_result"
    }


def interrupted_results(ids: list[str]) -> list[BetaToolResultBlockParam]:
    return [
        {
            "type": "tool_result",
            "tool_use_id": i,
            "content": _INTERRUPTED_TOOL_RESULT,
            "is_error": True,
        }
        for i in ids
    ]


def _drop_stranded_server_tool_uses(
    messages: list[BetaMessageParam],
) -> list[BetaMessageParam]:
    """Return a copy of `messages` with unanswered *server* tool uses
    dropped from every assistant message except the conversation's final
    message.

    A `pause_turn` round ends with a `server_tool_use` the server is
    still working on. While that round is the last message, the orphan
    tells the server where to resume. Once anything follows it (a new
    user turn after a barge-in, an error, or the round budget running
    out), the API rejects the request::

        `code_execution` tool use with id srvtoolu_... was found
        without a corresponding `code_execution_tool_result` block

    A server result can't be fabricated, so dropping is the only repair.
    Blocks nested under a dropped call (`caller.tool_id`) and results
    addressed to it go too. A use counts as answered if any message
    answers it: a paused round and its continuation commit to different
    assistant messages.
    """
    answered = _server_tool_result_ids(messages)
    out: list[BetaMessageParam] = []
    last = len(messages) - 1
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if i == last or msg["role"] != "assistant" or not isinstance(content, list):
            out.append(msg)
            continue
        stranded = _stranded_ids(content, answered)
        if not stranded:
            out.append(msg)
            continue
        kept = [
            b for b in cast(list[Any], content) if not _belongs_to_stranded(b, stranded)
        ]
        # The API rejects an empty content list, so a message that was
        # nothing but a stranded call keeps a placeholder.
        trimmed: list[BetaContentBlockParam] = kept or [
            {"type": "text", "text": _INTERRUPTED_TEXT}
        ]
        out.append({"role": "assistant", "content": trimmed})
    return out


def _server_tool_result_ids(messages: list[BetaMessageParam]) -> set[str]:
    """Every `tool_use_id` a server-tool result addresses, conversation-wide."""
    answered: set[str] = set()
    for msg in messages:
        for block in _blocks(msg.get("content")):
            block_type = block.get("type")
            # "tool_result" (no prefix) is a client result — that side is
            # `_pair_orphan_tool_uses`'s business, not this one.
            if (
                isinstance(block_type, str)
                and block_type.endswith("tool_result")
                and block_type != "tool_result"
                and isinstance(block.get("tool_use_id"), str)
            ):
                answered.add(block["tool_use_id"])
    return answered


def _stranded_ids(content: object, answered: set[str]) -> set[str]:
    return {
        block["id"]
        for block in _blocks(content)
        if block.get("type") == "server_tool_use"
        and isinstance(block.get("id"), str)
        and block["id"] not in answered
    }


def _blocks(content: object) -> list[dict[str, Any]]:
    """The dict blocks of a message's content. Stored history is loaded
    unchecked, so anything else is skipped rather than assumed away."""
    if not isinstance(content, list):
        return []
    return [b for b in cast(list[Any], content) if isinstance(b, dict)]


def _belongs_to_stranded(block: object, stranded: set[str]) -> bool:
    """True for a stranded call itself, a block nested under one, or a
    result addressed to one."""
    if not isinstance(block, dict):
        return False
    if block.get("id") in stranded or block.get("tool_use_id") in stranded:
        return True
    caller = block.get("caller")
    return isinstance(caller, dict) and caller.get("tool_id") in stranded


def repaired(messages: list[BetaMessageParam]) -> list[BetaMessageParam]:
    """The send-time view of `messages`, with both tool-pairing repairs.

    Stored history stays verbatim; whatever a cancelled turn left
    half-finished is fixed here instead of in each exit path. Pairing
    runs first because it can append a trailing user message, and
    whether a stranded `server_tool_use` may stay depends on its
    message still being last.
    """
    return _drop_stranded_server_tool_uses(_pair_orphan_tool_uses(messages))


def _pair_orphan_tool_uses(
    messages: list[BetaMessageParam],
) -> list[BetaMessageParam]:
    """Return a copy of `messages` in which every client `tool_use` is
    answered by a `tool_result` in the message right after it.

    The API rejects any request containing an unanswered tool_use, so one
    orphan would 400 every later turn of the session, and every
    `--resume` of it. A cancel (barge-in or shutdown) leaves one behind
    when it lands while a tool runs, or while stream_turn is suspended at
    `yield tail` between committing the tool_use and dispatching it.
    """
    out: list[BetaMessageParam] = []
    pending: list[str] = []
    for msg in messages:
        filler = _missing_results(pending, msg)
        if filler and msg["role"] == "user":
            msg = _lead_with_results(msg, filler)
        elif filler:
            out.append({"role": "user", "content": filler})
        out.append(msg)
        pending = _tool_use_ids(msg["content"]) if msg["role"] == "assistant" else []
    if pending:
        # The conversation ends on the tool_use itself — nothing followed
        # it to carry the results.
        out.append({"role": "user", "content": interrupted_results(pending)})
    return out


def _missing_results(
    pending: list[str], msg: BetaMessageParam
) -> list[BetaToolResultBlockParam]:
    """Interrupted results for whichever `pending` ids `msg` leaves unanswered."""
    if not pending:
        return []
    answered = _tool_result_ids(msg.get("content"))
    return interrupted_results([i for i in pending if i not in answered])


def _lead_with_results(
    msg: BetaUserMessageParam, filler: list[BetaToolResultBlockParam]
) -> BetaUserMessageParam:
    """`msg` with `filler` in front — tool_result blocks must lead the
    user message they sit in."""
    content = msg["content"]
    rest: list[BetaContentBlockParam] = (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else list(content)
    )
    return {"role": "user", "content": [*filler, *rest]}
