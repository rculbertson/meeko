"""Thin wrapper around the Anthropic async client.

Maintains the in-memory message history for a single Meeko session and
runs the tool-use loop against Claude's streaming API, yielding
sentence-sized text chunks as they are generated so the caller can
begin TTS before the full reply is ready.
"""

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, cast

import anthropic
from anthropic.types.beta import (
    BetaCacheControlEphemeralParam,
    BetaContentBlockParam,
    BetaContextManagementConfigParam,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolResultBlockParam,
    BetaToolUnionParam,
    BetaWebSearchTool20260209Param,
)

from meeko.message_history import interrupted_results, repaired, serialize_block
from meeko.sessions import SessionStore, StoredTurn
from meeko.tools.dispatch import ToolDispatcher

logger = logging.getLogger("meeko")

MODEL = "claude-sonnet-5"
MAX_TOKENS = 8192
MAX_TOOL_ROUNDS = 10

# Server-side compaction (beta `compact-2026-01-12`). When the API sees
# input tokens cross this threshold it summarizes the early portion of the
# message array in-flight and prepends a `compaction` block to the assistant
# response. SQLite remains the verbatim source of truth — the summary lives
# only in the in-memory message array (see `_persist`).
COMPACTION_BETA = "compact-2026-01-12"
COMPACTION_STRATEGY = "compact_20260112"
DEFAULT_COMPACTION_TRIGGER_TOKENS = 150000

# Anthropic-hosted web search server tool. When enabled, Sonnet decides
# per-turn whether to issue searches; results are inlined into the
# assistant message as `server_tool_use` + `web_search_tool_result`
# blocks without any client-side dispatch.
#
# `max_uses` reads like a quality dial but behaves as a circuit breaker.
# Searches sometimes hang server-side, and the budget covers *attempts*,
# so a loose cap buys retries of a search that is already timing out.
# Measured on one two-part question, time to Meeko's first spoken
# sentence, runs interleaved so load drift hit both caps:
#
#     cap  runs  time to first sentence     outcome
#       2     1  24.3s                      ran out; said so out loud
#       4     3  17.2 / 22.3 / 25.3s        clean answer every time
#       8     3  291.9 / 296.5 / 395.5s     clean answer, 5-7 min late
#
# Hence 4: enough attempts to finish a two-part question, few enough to
# trip before the user gives up. Raising it is not a latency/quality
# trade — it is strictly worse. Absolute times drift a lot with
# Anthropic-side load; the ordering is what holds. See issue #118.
DEFAULT_WEB_SEARCH_ENABLED = True
DEFAULT_WEB_SEARCH_MAX_USES = 4


def _context_management(trigger_tokens: int) -> BetaContextManagementConfigParam:
    return {
        "edits": [
            {
                "type": COMPACTION_STRATEGY,
                "trigger": {"type": "input_tokens", "value": trigger_tokens},
            }
        ]
    }


def _web_search_tool(max_uses: int) -> BetaWebSearchTool20260209Param:
    return {
        "type": "web_search_20260209",
        "name": "web_search",
        "max_uses": max_uses,
    }


# Split on terminal punctuation that looks like a real sentence break:
#   - not preceded by a capital letter (skips "U.S.", "N.Y.", "Ph.D.")
#   - followed by whitespace + a capital letter (skips "U.S. president",
#     "i.e. something", ellipses mid-thought)
# Still false-splits rare cases like "Mr. Smith", which the
# inter-sentence pause smooths over.
_SENTENCE_END_RE = re.compile(r"(?<![A-Z])[.!?](?=\s+[A-Z])")


def _pop_sentences(buffer: str) -> tuple[list[str], str]:
    """Return (complete_sentences, remaining_buffer) — splits on
    terminal punctuation and keeps any trailing partial sentence."""
    sentences: list[str] = []
    last_end = 0
    for m in _SENTENCE_END_RE.finditer(buffer):
        end = m.end()
        piece = buffer[last_end:end].strip()
        if piece:
            sentences.append(piece)
        last_end = end
    return sentences, buffer[last_end:]


_CACHE_CONTROL: BetaCacheControlEphemeralParam = {"type": "ephemeral"}


def _location_block(latitude: float, longitude: float) -> BetaTextBlockParam:
    """A small system block carrying the user's home coordinates.

    Stable per host, so it lives inside the cached prefix (no
    `cache_control` of its own — the breakpoint on the profile-prompt
    block covers it). Sonnet reverse-geocodes the coords from training
    data when needed, so a single (lat, lon) suffices for any
    location-aware question.
    """
    return {
        "type": "text",
        "text": (
            f"The user's home location is approximately {latitude}, "
            f"{longitude} (decimal degrees). Use this when answering "
            "questions that depend on where the user is — local "
            "weather, daylight, regional references, and similar."
        ),
    }


def _today_block() -> BetaTextBlockParam:
    """A small, uncached system block carrying the user's local date and time.

    Sonnet uses this to interpret relative time references like "yesterday"
    in `list_sessions` calls and to answer "what time is it?" directly.
    Recomputed per turn so the clock stays fresh and long-running sessions
    that span midnight don't see a stale date.
    """
    now = datetime.now().astimezone()
    tz = now.tzname() or "local time"
    return {
        "type": "text",
        "text": (
            f"Today is {now.strftime('%Y-%m-%d (%A)')} and the current "
            f"local time is {now.strftime('%-I:%M %p')} {tz}. "
            "Use this when interpreting relative time references "
            "or when asked about the current date or time."
        ),
    }


def _system_blocks(
    prompt: str,
    latitude: float | None = None,
    longitude: float | None = None,
) -> list[BetaTextBlockParam]:
    """System blocks: optional location, the profile prompt, then today's date.

    The cache breakpoint sits on the profile prompt, so the stable
    `tools + location + prompt` prefix is cached and the per-turn date
    block after it can't invalidate it.
    """
    blocks: list[BetaTextBlockParam] = []
    if latitude is not None and longitude is not None:
        blocks.append(_location_block(latitude, longitude))
    blocks.append({"type": "text", "text": prompt, "cache_control": _CACHE_CONTROL})
    blocks.append(_today_block())
    return blocks


def _with_cache_breakpoint(
    messages: list[BetaMessageParam],
) -> list[BetaMessageParam]:
    """Return a shallow copy of `messages` with a cache breakpoint on the
    last block of the last message.

    On turn N+1 the prior turn's tail becomes the longest cached prefix,
    so we move the breakpoint forward each call. The stored messages stay
    in their canonical (str | list[block]) shape — annotation lives only
    on the send-time view, so SQLite persistence stays clean.
    """
    if not messages:
        return messages
    out = list(messages)
    last = out[-1]
    if last["role"] == "system":
        return out
    content = last["content"]
    new_content: list[BetaContentBlockParam]
    if isinstance(content, str):
        new_content = [
            {"type": "text", "text": content, "cache_control": _CACHE_CONTROL}
        ]
    else:
        # Stored blocks are always dicts (see serialize_block), though the
        # SDK's union also admits its response models. Not every block type
        # declares cache_control, hence the cast; the API accepts it on the
        # ones Meeko sends.
        new_content = list(content)
        tail = new_content[-1]
        if isinstance(tail, dict):
            new_content[-1] = cast(
                BetaContentBlockParam, {**tail, "cache_control": _CACHE_CONTROL}
            )
    if last["role"] == "user":
        out[-1] = {"role": "user", "content": new_content}
    else:
        out[-1] = {"role": "assistant", "content": new_content}
    return out


class ClaudeClient:
    def __init__(
        self,
        *,
        api_key: str,
        system_prompt: str,
        dispatcher: ToolDispatcher,
        store: SessionStore | None = None,
        session_id: str | None = None,
        create_session_fn: Callable[[], Awaitable[str]] | None = None,
        compaction_trigger_tokens: int = DEFAULT_COMPACTION_TRIGGER_TOKENS,
        web_search_enabled: bool = DEFAULT_WEB_SEARCH_ENABLED,
        web_search_max_uses: int = DEFAULT_WEB_SEARCH_MAX_USES,
        latitude: float | None = None,
        longitude: float | None = None,
    ):
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._profile_prompt = system_prompt
        self._latitude = latitude
        self._longitude = longitude
        self._dispatcher = dispatcher
        self._tools: list[BetaToolUnionParam] = [*dispatcher.get_all_definitions()]
        if web_search_enabled:
            self._tools = [*self._tools, _web_search_tool(web_search_max_uses)]
        self._messages: list[BetaMessageParam] = []
        self._store = store
        self._session_id = session_id
        self._create_session_fn = create_session_fn
        self._session_create_lock = asyncio.Lock()
        self._context_management = _context_management(compaction_trigger_tokens)

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def set_system_prompt(self, prompt: str) -> None:
        self._profile_prompt = prompt

    def load_history(self, messages: Sequence[StoredTurn]) -> None:
        """Replace the history with turns loaded from SQLite. Stored turns
        are JSON the type checker can't see into; they were persisted from
        this class's own well-typed messages, so they're trusted as-is."""
        self._messages = cast(list[BetaMessageParam], list(messages))

    def reset_session(self) -> None:
        """Drop in-memory history and clear the bound SQLite session_id.

        Called by `apply_post_turn_session_change` after `end_session` /
        `new_session` so
        subsequent turns persist to a fresh row (lazily created on first
        persist) and don't carry the prior conversation into a new wake
        cycle."""
        self._messages = []
        self._session_id = None

    def rebind_session(self, session_id: str) -> None:
        """Rebind to a different SQLite session_id without touching history.

        Called by `apply_post_turn_session_change` after `load_history`
        swaps the message array so subsequent turns persist to the loaded
        session's row."""
        self._session_id = session_id

    async def stream_turn(self, user_text: str) -> AsyncIterator[str]:
        """Yield sentence chunks as Claude generates them, running the
        tool-use loop across rounds. The caller drives TTS per chunk."""
        self._messages.append({"role": "user", "content": user_text})
        await self._persist("user", user_text)

        # Every round, including a `pause_turn` round, commits its own
        # blocks. The API merges consecutive same-role turns (checked
        # live in tests/test_claude_api_contract.py), and a resume
        # request must end with the paused content.
        for round_idx in range(MAX_TOOL_ROUNDS):
            api_start = time.perf_counter()
            ttft_ms: int | None = None
            buffer = ""
            # What this round streamed, committed if it ends early.
            streamed_text = ""

            try:
                async with self._client.beta.messages.stream(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=_system_blocks(
                        self._profile_prompt, self._latitude, self._longitude
                    ),
                    tools=self._tools,
                    messages=_with_cache_breakpoint(repaired(self._messages)),
                    betas=[COMPACTION_BETA],
                    context_management=self._context_management,
                ) as stream:
                    async for delta in stream.text_stream:
                        if ttft_ms is None:
                            ttft_ms = int((time.perf_counter() - api_start) * 1000)
                            logger.debug(
                                "[timing] claude round=%d ttft=%dms",
                                round_idx,
                                ttft_ms,
                            )
                        buffer += delta
                        streamed_text += delta
                        sentences, buffer = _pop_sentences(buffer)
                        for s in sentences:
                            yield s
                    final = await stream.get_final_message()
            except asyncio.CancelledError, GeneratorExit, Exception:
                await self._commit_partial_assistant(streamed_text)
                raise

            await self._commit_assistant([serialize_block(b) for b in final.content])

            if tail := buffer.strip():
                yield tail

            self._log_round_usage(round_idx, api_start, final)

            if final.stop_reason == "pause_turn":
                # Server tool still running; the next request resumes it.
                continue

            if final.stop_reason != "tool_use":
                return

            await self._dispatch_tool_calls(final)

        logger.warning("Exceeded MAX_TOOL_ROUNDS without a text response")

    async def _commit_partial_assistant(self, streamed_text: str) -> None:
        """Record what Claude got through before a barge-in, consumer
        exit, or API error ended the round, so the next turn reads as a
        reply to it. With nothing streamed, the next user message merges
        with this one, which the API accepts."""
        text = streamed_text.strip()
        if not text:
            return
        partial: list[BetaContentBlockParam] = [{"type": "text", "text": text}]
        self._messages.append({"role": "assistant", "content": partial})
        # Best-effort: at shutdown asyncio finalizes stream_turn after the
        # store is closed, so this can fail. The in-memory commit above is
        # what the next turn needs.
        try:
            await self._persist("assistant", partial)
        except Exception:
            logger.debug(
                "partial-turn persist skipped (store likely closed)",
                exc_info=True,
            )

    async def _commit_assistant(
        self, assistant_blocks: list[BetaContentBlockParam]
    ) -> None:
        # Must run before stream_turn yields the trailing sentence: a cancel
        # at that `yield` raises GeneratorExit outside its try/except, so a
        # commit placed after the yield would never run.
        #
        # The compaction summary stays in memory, so the server doesn't
        # re-summarize the prefix, but not on disk, which keeps the
        # verbatim transcript.
        self._messages.append({"role": "assistant", "content": assistant_blocks})
        persisted_blocks = [
            b
            for b in assistant_blocks
            if not (isinstance(b, dict) and b.get("type") == "compaction")
        ]
        await self._persist("assistant", persisted_blocks)

    def _log_round_usage(self, round_idx: int, api_start: float, final: Any) -> None:
        usage = getattr(final, "usage", None)
        logger.debug(
            "[timing] claude round=%d api_total=%dms in_tok=%s out_tok=%s "
            "cache_create=%s cache_read=%s stop=%s",
            round_idx,
            int((time.perf_counter() - api_start) * 1000),
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
            getattr(usage, "cache_creation_input_tokens", None),
            getattr(usage, "cache_read_input_tokens", None),
            final.stop_reason,
        )
        for it in getattr(usage, "iterations", None) or []:
            if getattr(it, "type", None) == "compaction":
                logger.info(
                    "[compaction] round=%d in_tok=%s out_tok=%s",
                    round_idx,
                    getattr(it, "input_tokens", None),
                    getattr(it, "output_tokens", None),
                )

    async def _dispatch_tool_calls(self, final: Any) -> None:
        tool_uses = [b for b in final.content if b.type == "tool_use"]
        tool_results: list[BetaToolResultBlockParam] = []
        try:
            for block in tool_uses:
                tool_results.append(await self._run_tool(block))
        except asyncio.CancelledError:
            # Barge-in mid-dispatch. Commit what already ran, so Sonnet isn't
            # told a timer that really started was "not run" (the send-time
            # filler can't know which ones finished), and mark only the rest
            # as interrupted.
            done = {r["tool_use_id"] for r in tool_results}
            tool_results += interrupted_results(
                [b.id for b in tool_uses if b.id not in done]
            )
            self._messages.append({"role": "user", "content": tool_results})
            # Best-effort, as in _commit_partial_assistant: at shutdown the
            # store may already be closed.
            try:
                await self._persist("user", tool_results)
            except Exception:
                logger.debug("interrupted tool-results persist skipped", exc_info=True)
            raise
        self._messages.append({"role": "user", "content": tool_results})
        await self._persist("user", tool_results)

    async def _run_tool(self, block: Any) -> BetaToolResultBlockParam:
        try:
            result = await self._dispatcher.dispatch(block.name, block.input or {})
        except Exception:
            # The tool_use is already committed, so a raising handler must
            # still produce a result or the history is left unanswered.
            # Report the failure to Sonnet as the tool's result instead, so
            # it can tell the user and the conversation carries on.
            logger.exception("Tool %s failed", block.name)
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"The {block.name} tool failed with an internal error.",
                "is_error": True,
            }
        return {"type": "tool_result", "tool_use_id": block.id, "content": result}

    async def _persist(
        self, role: str, content: str | Sequence[BetaContentBlockParam]
    ) -> None:
        if self._store is None:
            return
        if self._session_id is None:
            if self._create_session_fn is None:
                return
            async with self._session_create_lock:
                if self._session_id is None:
                    try:
                        sid = await self._create_session_fn()
                    except Exception:
                        logger.error(
                            "create_session_fn raised; skipping persist",
                            exc_info=True,
                        )
                        return
                    if not sid:
                        logger.error(
                            "create_session_fn returned empty id; skipping persist"
                        )
                        return
                    self._session_id = sid
        await self._store.persist_turn(self._session_id, role, content)
