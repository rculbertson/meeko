"""Routing for Deepgram STT turn events.

Decides what each `StartOfTurn` / `EndOfTurn` means given the session's
current state, and queues the transcripts that should actually drive a
Claude turn.

The loop must always drain `stt_session.events()` — backpressure here
parks the websocket's transfer_data task, starves pong frames and trips
Deepgram's keepalive watchdog with a 1011 mid-reply. So routing is a
synchronous decision per event and the slow Claude+TTS work happens in
the turn worker, on the far side of `turn_queue`.

The interesting cases are all about *not* driving a turn:

* `EndOfTurn` in IDLE — mic audio is gated behind the wake word, so a
  stray transcript here must not start a conversation.
* `EndOfTurn` in SPEAKING — a barge-in would have flipped the state to
  LISTENING already, so reaching this branch means no `StartOfTurn`
  triggered one. With AEC on, that is the assistant's own voice.
* An empty transcript — Deepgram closes turns on silence too.
"""

import asyncio
import logging
from collections.abc import Callable

from meeko.deepgram_stt import SttSession, TurnEvent
from meeko.orchestrator.idle import IdleController
from meeko.orchestrator.state import State, StateManager

logger = logging.getLogger("meeko")


class SttEventRouter:
    """Turns STT events into state changes and queued user turns."""

    def __init__(
        self,
        *,
        state_manager: StateManager,
        idle: IdleController,
        turn_queue: asyncio.Queue,
        request_barge_in: Callable[[], None],
        stop_event: asyncio.Event,
    ) -> None:
        self._state = state_manager
        self._idle = idle
        self._turn_queue = turn_queue
        self._request_barge_in = request_barge_in
        self._stop_event = stop_event

    async def run(self, stt_session: SttSession) -> None:
        """Drain the session's events until it ends or we're shutting down."""
        # Possible latency win: start the Claude request on EagerEndOfTurn
        # and cancel it on TurnResumed, at the cost of discarded requests.
        async for ev in stt_session.events():
            if self._stop_event.is_set():
                return
            await self.handle(ev)

    async def handle(self, ev: TurnEvent) -> None:
        """Route one turn event. Ignores event types we don't act on."""
        if ev.event == "StartOfTurn":
            self._on_start_of_turn()
            return
        if ev.event == "EndOfTurn":
            await self._on_end_of_turn(ev)

    def _on_start_of_turn(self) -> None:
        logger.info("User started speaking (state=%s)", self._state.state.name)
        self._idle.cancel()
        if self._state.state in (State.SPEAKING, State.PROCESSING):
            # Barge-in: the user talks over the reply, or before its first
            # audio (often over a second after EndOfTurn).
            self._request_barge_in()
            # Must follow the barge-in: set_listening_active is a no-op until
            # request_barge_in has moved state to LISTENING.
            self._state.set_listening_active(True)
        elif self._state.state == State.LISTENING:
            self._state.set_listening_active(True)

    async def _on_end_of_turn(self, ev: TurnEvent) -> None:
        text = ev.transcript.strip()
        if self._state.state == State.IDLE:
            # Mic audio is gated behind the wake word; ignore strays.
            return
        if self._state.state == State.SPEAKING:
            # No StartOfTurn barged in first, so this is residual echo.
            # The count goes out at INFO (the transcript stays DEBUG): a
            # burst of these means AEC stopped working.
            logger.info("[echo?] dropped a %d-char transcript", len(text))
            logger.debug("[echo?] %s", text)
            return
        # Before the empty-transcript return, or that path leaves the ring
        # on the bright "hearing you" cyan.
        self._state.set_listening_active(False)
        if not text:
            return
        await self._turn_queue.put(text)
