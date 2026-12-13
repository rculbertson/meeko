"""The turn worker and barge-in.

`TurnWorker.run()` is the long-lived consumer on the far side of the turn
queue: it takes one user transcript at a time, runs the Claude+TTS turn,
then applies whatever session change the turn requested. It lives at
`run()` scope rather than per STT session, so an STT reconnect mid-reply
doesn't cut TTS off mid-sentence or lose the in-flight turn.

`request_barge_in()` is how `SttEventRouter` interrupts it. The turn runs
as its own sub-task so a barge-in can cancel just that turn and leave the
worker running; a shutdown cancel of the worker itself must still
propagate. Both arrive in the worker as the same `CancelledError`, and the
only thing that tells them apart is the flag `request_barge_in()` sets
before cancelling. `stop_event` can't, because main()'s signal handler
cancels every task, the worker included, before `run()`'s `finally` in
meeko/main.py sets it.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

from meeko.leds import LedController
from meeko.orchestrator.idle import IDLE_TIMEOUT_SENTINEL, IdleController
from meeko.orchestrator.state import State, StateManager

logger = logging.getLogger("meeko")


class TurnWorker:
    """Drives queued user turns and cancels the in-flight one on barge-in.

    ``start_turn(text)`` must return the turn's coroutine without awaiting
    it (in production, ``speaker.speak_stream(claude.stream_turn(text))``);
    it becomes the cancellable sub-task. ``apply_session_change()`` runs
    the post-turn session handling and returns the next State.
    """

    def __init__(
        self,
        *,
        turn_queue: asyncio.Queue,
        state_manager: StateManager,
        idle: IdleController,
        leds: LedController,
        start_turn: Callable[[str], Coroutine[Any, Any, None]],
        apply_session_change: Callable[[], Awaitable[State]],
        stop_event: asyncio.Event,
    ) -> None:
        self._turn_queue = turn_queue
        self._state = state_manager
        self._idle = idle
        self._leds = leds
        self._start_turn = start_turn
        self._apply_session_change = apply_session_change
        self._stop_event = stop_event
        self._current_speak_task: asyncio.Task | None = None
        # Tells a barge-in cancel from a shutdown cancel; see module docstring.
        self._barge_in_requested = False

    def request_barge_in(self) -> None:
        """Cancel the in-flight speak task, if any. Called when the user
        starts talking during SPEAKING or PROCESSING."""
        # Set LISTENING now, even with no task to cancel (a timer
        # announcement isn't cancellable from here), so the router queues
        # the user's next EndOfTurn instead of dropping it as echo.
        self._idle.cancel()
        self._state.set(State.LISTENING)
        if self._current_speak_task is not None and not self._current_speak_task.done():
            logger.info("Barge-in: cancelling in-flight reply")
            self._barge_in_requested = True
            self._current_speak_task.cancel()

    async def run(self) -> None:
        """Drive Claude + TTS for queued user turns, one at a time."""
        while not self._stop_event.is_set():
            item = await self._turn_queue.get()
            self._idle.cancel()
            if item is IDLE_TIMEOUT_SENTINEL:
                # IdleController already requested the session end; no
                # Claude turn, so no new idle window either.
                new_state = await self._apply_session_change()
                self._state.set(new_state)
                continue
            text = item
            assert isinstance(text, str)
            logger.debug("[user] %s", text)
            self._state.set(State.PROCESSING)
            t_turn = time.perf_counter()
            self._current_speak_task = asyncio.create_task(self._start_turn(text))
            try:
                await self._current_speak_task
            except asyncio.CancelledError:
                self._state.set(State.LISTENING)
                self._current_speak_task = None
                if not self._barge_in_requested:
                    raise
                self._barge_in_requested = False
                logger.info("Barge-in: turn cancelled, returning to LISTENING")
                continue
            except Exception:
                logger.exception("Claude turn failed")
                # State before the error flash: the reverse order makes
                # the LED worker see a queued state change and cut the
                # flash short.
                self._state.set(State.LISTENING)
                self._leds.error()
                self._current_speak_task = None
                continue
            self._current_speak_task = None
            logger.debug(
                "[timing] turn_total_eot_to_speak_done=%dms",
                int((time.perf_counter() - t_turn) * 1000),
            )
            # Not caught, here or on the sentinel path: a failure ends the
            # worker, and meeko.main.run() exits non-zero so systemd restarts
            # Meeko with clean state.
            new_state = await self._apply_session_change()
            if new_state == State.LISTENING:
                self._idle.start_post_turn()
            self._state.set(new_state)
