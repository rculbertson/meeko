"""Tests for meeko.message_history: replay serialization and the
send-time repairs that keep a history the API will accept.

Everything here goes through the module's public functions,
`serialize_block` and `repaired`, so the helpers behind them can change
freely.
"""

from types import SimpleNamespace

from meeko.message_history import repaired, serialize_block


def _tool_use(tid: str) -> dict:
    return {"type": "tool_use", "id": tid, "name": "echo", "input": {}}


def _tool_result(tid: str, content: str = "ok") -> dict:
    return {"type": "tool_result", "tool_use_id": tid, "content": content}


class _NonEmptyText:
    """Equal to any non-blank string: the exact wording can change, but an
    empty result would never tell Sonnet its tool call was interrupted."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and bool(other.strip())


def _interrupted(tid: str) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": tid,
        "content": _NonEmptyText(),
        "is_error": True,
    }


def test_answered_client_tool_uses_are_left_alone():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [_tool_use("t1")]},
        {"role": "user", "content": [_tool_result("t1")]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    assert repaired(msgs) == msgs


def test_interrupted_results_lead_the_next_user_message():
    """The barge-in case: the next turn's plain-string user message follows
    the orphan. The results must come first in that message."""
    msgs = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [_tool_use("t1"), _tool_use("t2")]},
        {"role": "user", "content": "never mind"},
    ]
    out = repaired(msgs)
    assert out[2] == {
        "role": "user",
        "content": [
            _interrupted("t1"),
            _interrupted("t2"),
            {"type": "text", "text": "never mind"},
        ],
    }
    # Send-time view only: stored history stays verbatim.
    assert msgs[2] == {"role": "user", "content": "never mind"}


def test_only_the_missing_tool_results_are_filled():
    msgs = [
        {"role": "assistant", "content": [_tool_use("t1"), _tool_use("t2")]},
        {"role": "user", "content": [_tool_result("t1")]},
    ]
    out = repaired(msgs)
    assert out[1]["content"] == [_interrupted("t2"), _tool_result("t1")]


def test_a_user_message_is_inserted_between_assistants():
    msgs = [
        {"role": "assistant", "content": [_tool_use("t1")]},
        {"role": "assistant", "content": [{"type": "text", "text": "…"}]},
    ]
    out = repaired(msgs)
    assert out == [
        msgs[0],
        {"role": "user", "content": [_interrupted("t1")]},
        msgs[1],
    ]


def test_a_trailing_client_tool_use_is_answered():
    msgs = [{"role": "assistant", "content": [_tool_use("t1")]}]
    out = repaired(msgs)
    assert out[-1] == {"role": "user", "content": [_interrupted("t1")]}


def test_serialize_server_tool_use_strips_helper_fields():

    block = SimpleNamespace(
        type="server_tool_use",
        id="srvtoolu_abc",
        name="web_search",
        input={"query": "claude shannon"},
        # Mimic an SDK helper field that the Messages API rejects on input.
        parsed_output={"foo": "bar"},
    )
    assert serialize_block(block) == {
        "type": "server_tool_use",
        "id": "srvtoolu_abc",
        "name": "web_search",
        "input": {"query": "claude shannon"},
    }


# `web_search_20260209` runs dynamic filtering: Sonnet calls `web_search`
# from inside `code_execution`, and each nested block carries a `caller`
# pointing back at the code_execution tool_use. Dropping it on replay
# makes the API report the outer code_execution's result as missing and
# 400 the request — confirmed against the live API by replaying a
# captured paused turn with and without the field.
_CALLER = {"tool_id": "srvtoolu_outer", "type": "code_execution_20260120"}


def _caller_obj():
    """A `caller` the way the SDK hands it over: a model, not a dict."""
    return SimpleNamespace(model_dump=lambda: dict(_CALLER))


def test_serialize_server_tool_use_preserves_caller():

    block = SimpleNamespace(
        type="server_tool_use",
        id="srvtoolu_nested",
        name="web_search",
        input={"query": "tallest building in Dallas"},
        caller=_caller_obj(),
    )
    assert serialize_block(block) == {
        "type": "server_tool_use",
        "id": "srvtoolu_nested",
        "name": "web_search",
        "input": {"query": "tallest building in Dallas"},
        "caller": _CALLER,
    }


def test_serialize_web_search_tool_result_preserves_caller():

    block = SimpleNamespace(
        type="web_search_tool_result",
        tool_use_id="srvtoolu_nested",
        content=[],
        caller=_caller_obj(),
    )
    serialized = serialize_block(block)
    assert serialized["caller"] == _CALLER
    assert serialized["tool_use_id"] == "srvtoolu_nested"


def test_serialize_caller_accepts_a_plain_dict():
    """A `caller` that is already a plain dict is kept as-is."""

    block = SimpleNamespace(
        type="server_tool_use",
        id="srvtoolu_nested",
        name="web_search",
        input={},
        caller=dict(_CALLER),
    )
    assert serialize_block(block)["caller"] == _CALLER


def test_serialize_nested_search_turn_keeps_every_caller():
    """The real shape of a dynamic-filtering turn: an outer
    code_execution with no caller of its own, then nested web_search
    calls and their results, each tagged with the outer call's id. Every
    tag must survive, or the replay 400s."""

    turn = [
        SimpleNamespace(
            type="server_tool_use",
            id="srvtoolu_outer",
            name="code_execution",
            input={"code": "web_search(...)"},
        ),
        SimpleNamespace(
            type="server_tool_use",
            id="srvtoolu_nested",
            name="web_search",
            input={"query": "x"},
            caller=_caller_obj(),
        ),
        SimpleNamespace(
            type="web_search_tool_result",
            tool_use_id="srvtoolu_nested",
            content=[],
            caller=_caller_obj(),
        ),
    ]
    serialized = [serialize_block(b) for b in turn]

    assert "caller" not in serialized[0]
    assert all(b["caller"] == _CALLER for b in serialized[1:])


def test_serialize_web_search_tool_result_preserves_encrypted_content():

    result_item = SimpleNamespace(
        type="web_search_result",
        url="https://example.com/a",
        title="Example",
        encrypted_content="ENC1",
        page_age="April 30, 2025",
        # SDK helper that must not survive into the next request.
        extra_helper="strip-me",
    )
    block = SimpleNamespace(
        type="web_search_tool_result",
        tool_use_id="srvtoolu_abc",
        content=[result_item],
    )
    serialized = serialize_block(block)
    assert serialized["type"] == "web_search_tool_result"
    assert serialized["tool_use_id"] == "srvtoolu_abc"
    [item] = serialized["content"]
    assert item == {
        "type": "web_search_result",
        "url": "https://example.com/a",
        "title": "Example",
        "encrypted_content": "ENC1",
        "page_age": "April 30, 2025",
    }


def test_serialize_web_search_tool_result_error_shape():

    error_content = SimpleNamespace(
        type="web_search_tool_result_error",
        error_code="max_uses_exceeded",
        model_dump=lambda: {
            "type": "web_search_tool_result_error",
            "error_code": "max_uses_exceeded",
        },
    )
    block = SimpleNamespace(
        type="web_search_tool_result",
        tool_use_id="srvtoolu_err",
        content=error_content,
    )
    serialized = serialize_block(block)
    assert serialized["content"] == {
        "type": "web_search_tool_result_error",
        "error_code": "max_uses_exceeded",
    }


_PAUSED_CONTENT = [
    {"type": "text", "text": "Let me look that up."},
    {
        "type": "server_tool_use",
        "id": "srvtoolu_outer",
        "name": "code_execution",
        "input": {"code": "web_search(...)"},
    },
    {
        "type": "server_tool_use",
        "id": "srvtoolu_nested",
        "name": "web_search",
        "input": {"query": "x"},
        "caller": {"tool_id": "srvtoolu_outer", "type": "code_execution_20260120"},
    },
]


def test_stranded_server_tool_use_is_kept_when_it_trails_the_history():
    """The resume case: the paused content is the last message, and its
    trailing orphan is what tells the server where to pick up."""

    messages = [
        {"role": "user", "content": "what's the weather?"},
        {"role": "assistant", "content": _PAUSED_CONTENT},
    ]
    assert repaired(messages) == messages


def test_stranded_server_tool_use_is_dropped_once_a_turn_follows():
    """The barge-in case: a user turn after the paused content would
    otherwise 400 the request, and every later turn of the session."""

    messages = [
        {"role": "user", "content": "what's the weather?"},
        {"role": "assistant", "content": _PAUSED_CONTENT},
        {"role": "user", "content": "never mind"},
    ]
    out = repaired(messages)

    # The nested call goes with the outer one it was made from.
    assert out[1]["content"] == [{"type": "text", "text": "Let me look that up."}]
    # Everything else is untouched, and the input list isn't mutated.
    assert out[0] == messages[0] and out[2] == messages[2]
    assert len(messages[1]["content"]) == 3


def test_answered_server_tool_uses_survive():

    content = [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_a",
            "name": "web_search",
            "input": {},
        },
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_a", "content": []},
    ]
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "and then?"},
    ]
    assert repaired(messages) == messages


def test_message_of_only_a_stranded_call_keeps_a_placeholder():
    """The API rejects an empty content list."""

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_a",
                    "name": "web_search",
                    "input": {},
                }
            ],
        },
        {"role": "user", "content": "never mind"},
    ]
    assert repaired(messages)[1]["content"] == [{"type": "text", "text": "…"}]


# A resumed pause_turn's continuation *starts* with the result for the
# tool use the previous message left unanswered — verified against the
# live API. With per-round commits the pair therefore spans two
# assistant messages, so "answered" has to be judged conversation-wide.
_RESUME_CONTINUATION = [
    {
        "type": "code_execution_tool_result",
        "tool_use_id": "srvtoolu_paused",
        "content": [],
    },
    {"type": "text", "text": "It's 54 and raining."},
]


def test_a_use_answered_by_the_next_message_is_not_stranded():
    """The pair spans two messages after a resume. Dropping the call
    here would strand its result instead — the mirror-image 400."""
    messages = [
        {"role": "user", "content": "what's the weather?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_paused",
                    "name": "code_execution",
                    "input": {},
                },
            ],
        },
        {"role": "assistant", "content": _RESUME_CONTINUATION},
        {"role": "user", "content": "thanks"},
    ]
    assert repaired(messages) == messages


def test_only_the_still_unanswered_call_is_dropped_across_rounds():
    """Two paused rounds: the first round's call gets answered by the
    second, whose own trailing call never does. Only the latter goes."""
    messages = [
        {"role": "user", "content": "research this"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_one",
                    "name": "code_execution",
                    "input": {},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "code_execution_tool_result",
                    "tool_use_id": "srvtoolu_one",
                    "content": [],
                },
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_two",
                    "name": "code_execution",
                    "input": {},
                },
            ],
        },
        {"role": "user", "content": "never mind"},
    ]
    out = repaired(messages)

    # Round 1's call survives: round 2 answers it.
    assert out[1] == messages[1]
    # Round 2's own trailing call goes, and its result for round 1 stays.
    assert [b["type"] for b in out[2]["content"]] == ["code_execution_tool_result"]


def test_a_result_addressed_to_a_dropped_call_goes_with_it():
    """Nothing may be left pointing at a block that isn't there."""
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_outer",
                    "name": "code_execution",
                    "input": {},
                },
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_nested",
                    "name": "web_search",
                    "input": {},
                    "caller": {
                        "tool_id": "srvtoolu_outer",
                        "type": "code_execution_20260120",
                    },
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_nested",
                    "content": [],
                    "caller": {
                        "tool_id": "srvtoolu_outer",
                        "type": "code_execution_20260120",
                    },
                },
            ],
        },
        {"role": "user", "content": "never mind"},
    ]
    # The outer call is never answered, so the whole group goes and the
    # message falls back to the placeholder.
    assert repaired(messages)[1]["content"] == [{"type": "text", "text": "…"}]


def test_non_dict_blocks_do_not_crash_the_filter():
    """Stored history is JSON cast in unchecked by `load_history`."""
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                "not a block",
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_a",
                    "name": "web_search",
                    "input": {},
                },
            ],
        },
        {"role": "user", "content": "never mind"},
    ]
    assert repaired(messages)[1]["content"] == ["not a block"]


def test_repaired_applies_both_repairs_to_one_history():
    """A barge-in during a paused web search can leave both kinds of
    orphan in the same session: a client `tool_use` with no result, and
    a server one the pause never finished. Each needs the opposite
    repair, and the send-time view needs both."""
    messages = [
        {"role": "user", "content": "timer and weather?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Looking."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_paused",
                    "name": "code_execution",
                    "input": {},
                },
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_a", "name": "set_timer", "input": {}}
            ],
        },
        {"role": "user", "content": "never mind"},
    ]
    out = repaired(messages)

    # The stranded server call is gone; its message keeps its text.
    assert out[1]["content"] == [{"type": "text", "text": "Looking."}]
    # The client tool_use is answered, and the results lead the user turn.
    answered = out[3]["content"]
    assert answered[0]["type"] == "tool_result"
    assert answered[0]["tool_use_id"] == "toolu_a"
    assert answered[0]["is_error"] is True
    assert answered[1] == {"type": "text", "text": "never mind"}
    # Input untouched — stored history stays verbatim.
    assert len(messages[1]["content"]) == 2


def test_repaired_drops_a_server_orphan_that_pairing_demotes():
    """Pairing can append a trailing user message, which takes "last"
    away from the message before it. A stranded `server_tool_use` is
    only allowed to stay while its message *is* last, so the drop has
    to see the list pairing produced, not the one it started from.

    The shape: one assistant message holding both an unanswered server
    call and an unanswered client call. Whether the API emits that is
    unknown; the repair shouldn't depend on the answer.
    """
    messages = [
        {"role": "user", "content": "set a timer and search for something"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_paused",
                    "name": "code_execution",
                    "input": {},
                },
                {"type": "tool_use", "id": "toolu_a", "name": "set_timer", "input": {}},
            ],
        },
    ]
    out = repaired(messages)

    # Pairing appended the interrupted result for the client call...
    assert out[-1]["role"] == "user"
    assert out[-1]["content"][0]["tool_use_id"] == "toolu_a"
    # ...so the server call is no longer trailing, and must be gone.
    assert [b["type"] for b in out[1]["content"]] == ["tool_use"]


def test_repaired_keeps_a_trailing_server_orphan_when_nothing_follows():
    """The resume case, unchanged by the ordering: the paused content is
    last and its trailing orphan is what tells the server to pick up."""
    messages = [
        {"role": "user", "content": "what's the weather?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Looking."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_paused",
                    "name": "code_execution",
                    "input": {},
                },
            ],
        },
    ]
    assert repaired(messages) == messages
