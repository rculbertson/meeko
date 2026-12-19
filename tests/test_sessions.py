"""Tests for the SQLite-backed SessionStore."""

import json
import sqlite3
from pathlib import Path

import pytest

from meeko.sessions import SessionStore, default_db_path


@pytest.fixture
async def store(tmp_path):
    s = SessionStore.open(tmp_path / "meeko.db")
    yield s
    await s.close()


async def test_open_creates_schema(tmp_path):
    db = tmp_path / "meeko.db"
    s = SessionStore.open(db)
    await s.close()

    conn = sqlite3.connect(str(db))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        conn.close()
    assert {"sessions", "turns"}.issubset(tables)


async def test_open_creates_parent_dir(tmp_path):
    nested = tmp_path / "a" / "b" / "meeko.db"
    s = SessionStore.open(nested)
    try:
        assert nested.exists()
    finally:
        await s.close()


async def test_create_session_persists_row(tmp_path, store):
    session_id = await store.create_session("query")
    assert isinstance(session_id, str) and len(session_id) == 36

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        row = conn.execute(
            "SELECT id, profile_name, created_at, last_active FROM sessions"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == session_id
    assert row[1] == "query"
    assert row[2] == row[3]  # created_at == last_active at creation


async def test_set_session_profile_updates_profile_only(store):
    """A mid-session switch rewrites profile_name and nothing else — in
    particular not last_active, which tracks conversation activity."""
    session_id = await store.create_session("query")
    before = await store.get_session(session_id)

    await store.set_session_profile(session_id, "conversation")

    after = await store.get_session(session_id)
    assert after["profile_name"] == "conversation"
    assert after["last_active"] == before["last_active"]
    assert after["title"] == before["title"]


async def test_persist_turn_roundtrip_string_content(tmp_path, store):
    session_id = await store.create_session("query")
    await store.persist_turn(session_id, "user", "hello world")

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        rows = conn.execute(
            "SELECT role, content FROM turns WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    finally:
        conn.close()
    assert rows == [("user", json.dumps("hello world"))]


async def test_persist_turn_roundtrip_block_list_content(tmp_path, store):
    session_id = await store.create_session("query")
    blocks = [
        {"type": "text", "text": "Hi."},
        {"type": "tool_use", "id": "t1", "name": "timer", "input": {"s": 60}},
    ]
    await store.persist_turn(session_id, "assistant", blocks)

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        content = conn.execute(
            "SELECT content FROM turns WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert json.loads(content) == blocks


async def test_persist_turn_updates_last_active(tmp_path, store):
    session_id = await store.create_session("query")

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        before = conn.execute(
            "SELECT last_active FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()[0]
    finally:
        conn.close()

    await store.persist_turn(session_id, "user", "hi")

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        after = conn.execute(
            "SELECT last_active FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert after >= before


async def test_multiple_sessions_isolated(tmp_path, store):
    a = await store.create_session("query")
    b = await store.create_session("pirate")
    await store.persist_turn(a, "user", "in a")
    await store.persist_turn(b, "user", "in b")
    await store.persist_turn(a, "assistant", [{"type": "text", "text": "ack a"}])

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        a_rows = conn.execute(
            "SELECT role FROM turns WHERE session_id = ? ORDER BY id", (a,)
        ).fetchall()
        b_rows = conn.execute(
            "SELECT role FROM turns WHERE session_id = ? ORDER BY id", (b,)
        ).fetchall()
    finally:
        conn.close()
    assert [r[0] for r in a_rows] == ["user", "assistant"]
    assert [r[0] for r in b_rows] == ["user"]


async def test_get_latest_returns_none_when_empty(store):
    assert await store.get_latest_session() is None


async def test_get_latest_returns_most_recent_by_last_active(store):
    a = await store.create_session("query")
    b = await store.create_session("pirate")
    # b was created later, so b should be latest
    latest = await store.get_latest_session()
    assert latest["id"] == b

    # Persisting a turn on `a` moves it to the top.
    await store.persist_turn(a, "user", "ping")
    latest = await store.get_latest_session()
    assert latest["id"] == a
    assert latest["profile_name"] == "query"
    assert latest["title"] is None

    # Same SessionRow shape as get_session, including the title once set.
    await store.update_session_metadata(a, "Ping test", "A summary.", "USER: ping")
    latest = await store.get_latest_session()
    assert latest["title"] == "Ping test"
    assert latest == await store.get_session(a)


async def test_get_session_by_id(store):
    sid = await store.create_session("query")
    row = await store.get_session(sid)
    assert row["id"] == sid
    assert row["profile_name"] == "query"
    assert await store.get_session("no-such-id") is None


async def test_list_sessions_orders_and_counts(store):
    a = await store.create_session("query")
    b = await store.create_session("pirate")
    await store.persist_turn(a, "user", "hi")
    await store.persist_turn(a, "assistant", [{"type": "text", "text": "hey"}])
    await store.persist_turn(b, "user", "yo")

    rows = await store.list_sessions()
    # b was created after a and has the later turn write; but a's last
    # turn is the most recent. Whichever has higher last_active comes
    # first — so just check ordering by last_active and turn counts.
    assert len(rows) == 2
    by_id = {r["id"]: r for r in rows}
    assert by_id[a]["turn_count"] == 2
    assert by_id[b]["turn_count"] == 1
    # Ordered by last_active DESC.
    assert rows[0]["last_active"] >= rows[1]["last_active"]


async def test_list_sessions_includes_title(store):
    """None until end-of-session summarization writes one."""
    sid = await store.create_session("query")
    await store.persist_turn(sid, "user", "hi")

    [row] = await store.list_sessions()
    assert row["title"] is None

    await store.update_session_metadata(
        session_id=sid, title="Planning the todo app", summary="s", transcript="t"
    )
    [row] = await store.list_sessions()
    assert row["title"] == "Planning the todo app"


async def test_load_turns_roundtrips_mixed_content(store):
    sid = await store.create_session("query")
    await store.persist_turn(sid, "user", "hello")
    blocks = [
        {"type": "text", "text": "Hi."},
        {"type": "tool_use", "id": "t1", "name": "echo", "input": {"v": 1}},
    ]
    await store.persist_turn(sid, "assistant", blocks)

    turns = await store.load_turns(sid)
    assert turns == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": blocks},
    ]


async def test_touch_session_updates_last_active(store):
    sid = await store.create_session("query")
    before = (await store.get_session(sid))["last_active"]
    await store.touch_session(sid)
    after = (await store.get_session(sid))["last_active"]
    assert after >= before


async def test_update_session_metadata_writes_row_and_fts(tmp_path, store):
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Todo app prototype",
        summary="Compared Supabase and SQLite as backends for a todo app.",
        transcript="USER: we should build a todo app\nASSISTANT: sounds good",
    )

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        row = conn.execute(
            "SELECT title, summary FROM sessions WHERE id = ?", (sid,)
        ).fetchone()
        fts_rows = conn.execute(
            "SELECT session_id, title, summary, transcript FROM sessions_fts "
            "WHERE session_id = ?",
            (sid,),
        ).fetchall()
    finally:
        conn.close()

    assert row == (
        "Todo app prototype",
        "Compared Supabase and SQLite as backends for a todo app.",
    )
    assert len(fts_rows) == 1
    assert fts_rows[0] == (
        sid,
        "Todo app prototype",
        "Compared Supabase and SQLite as backends for a todo app.",
        "USER: we should build a todo app\nASSISTANT: sounds good",
    )


async def test_update_session_metadata_is_idempotent(tmp_path, store):
    """Re-summarizing a session must replace the FTS row, not duplicate."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid, title="first", summary="old", transcript="old text"
    )
    await store.update_session_metadata(
        sid, title="second", summary="new", transcript="new text"
    )

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM sessions_fts WHERE session_id = ?", (sid,)
        ).fetchone()[0]
        latest = conn.execute(
            "SELECT title, summary, transcript FROM sessions_fts WHERE session_id = ?",
            (sid,),
        ).fetchone()
    finally:
        conn.close()
    assert count == 1
    assert latest == ("second", "new", "new text")


async def test_index_session_transcript_makes_untitled_session_searchable(
    tmp_path, store
):
    """Fallback FTS indexing lets keyword search match an unsummarized
    session while keeping sessions.title NULL for startup backfill."""
    sid = await store.create_session("query")
    await store.persist_turn(sid, "user", "Comparing Helix Midnight Luxe")
    await store.index_session_transcript(sid, "USER: Comparing Helix Midnight Luxe")

    hits = await store.search_sessions("Helix")
    assert len(hits) == 1
    assert hits[0]["session_id"] == sid
    assert hits[0]["title"] is None
    assert await store.list_untitled_sessions_with_turns() == [sid]

    # Once summarization later succeeds, the FTS row is replaced cleanly.
    await store.update_session_metadata(
        sid,
        title="Mattress research",
        summary="Compared Helix Midnight Luxe.",
        transcript="USER: Comparing Helix Midnight Luxe",
    )
    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM sessions_fts WHERE session_id = ?", (sid,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 1
    hits = await store.search_sessions("Helix")
    assert hits[0]["title"] == "Mattress research"


async def test_index_session_transcript_preserves_existing_title_and_summary(store):
    """When a previously summarized session gets new turns and fallback
    indexing runs before re-summarization, keep its existing title/summary."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Mattress research",
        summary="Discussed Helix models.",
        transcript="USER: Tell me about Helix",
    )
    await store.index_session_transcript(
        sid, "USER: Tell me about Helix\nUSER: What about Saatva?"
    )

    by_title = await store.search_sessions("Mattress")
    by_new_turn = await store.search_sessions("Saatva")
    assert [h["session_id"] for h in by_title] == [sid]
    assert by_title[0]["title"] == "Mattress research"
    assert [h["session_id"] for h in by_new_turn] == [sid]
    assert by_new_turn[0]["title"] == "Mattress research"


async def test_list_untitled_sessions_with_turns_skips_empty_and_titled(store):
    """Backfill candidates: sessions that have turns but no title yet.
    Empty sessions and already-titled sessions must be excluded."""
    empty_sid = await store.create_session("query")  # no turns, no title

    untitled_sid = await store.create_session("query")
    await store.persist_turn(untitled_sid, "user", "hello")

    titled_sid = await store.create_session("query")
    await store.persist_turn(titled_sid, "user", "hi")
    await store.update_session_metadata(
        titled_sid, title="Done", summary="s", transcript="hi"
    )

    candidates = await store.list_untitled_sessions_with_turns()
    assert candidates == [untitled_sid]
    assert empty_sid not in candidates
    assert titled_sid not in candidates


async def test_fts_match_finds_by_summary_and_transcript(tmp_path, store):
    sid_a = await store.create_session("query")
    sid_b = await store.create_session("query")
    await store.update_session_metadata(
        sid_a,
        title="Todo app",
        summary="Compared Supabase and SQLite.",
        transcript="discussed Redis as a cache layer",
    )
    await store.update_session_metadata(
        sid_b,
        title="Marketing brainstorm",
        summary="Ideas for the spring launch.",
        transcript="email campaigns and landing pages",
    )

    conn = sqlite3.connect(str(tmp_path / "meeko.db"))
    try:
        # Summary column match
        by_summary = conn.execute(
            "SELECT session_id FROM sessions_fts WHERE sessions_fts MATCH 'Supabase'"
        ).fetchall()
        # Transcript-only match (word only appears in transcript col)
        by_transcript = conn.execute(
            "SELECT session_id FROM sessions_fts WHERE sessions_fts MATCH 'Redis'"
        ).fetchall()
    finally:
        conn.close()

    assert [r[0] for r in by_summary] == [sid_a]
    assert [r[0] for r in by_transcript] == [sid_a]


async def test_search_sessions_returns_ranked_results(store):
    sid_a = await store.create_session("query")
    sid_b = await store.create_session("query")
    await store.update_session_metadata(
        sid_a,
        title="Todo app prototype",
        summary="Compared Supabase and SQLite as backends.",
        transcript="lots of back and forth about the schema",
    )
    await store.update_session_metadata(
        sid_b,
        title="Marketing brainstorm",
        summary="Ideas for the spring launch campaign.",
        transcript="email flows and landing page copy",
    )

    results = await store.search_sessions("todo app")
    assert len(results) >= 1
    assert results[0]["session_id"] == sid_a
    assert results[0]["title"] == "Todo app prototype"
    assert "last_active" in results[0]


async def test_search_sessions_title_outranks_transcript(store):
    """Title matches must rank above transcript-only matches.

    Regression: bm25() weights are positional across *all* columns including
    UNINDEXED ones, so a missing leading 0.0 for session_id silently shifts
    every weight one column to the left.
    """
    sid_title = await store.create_session("query")
    sid_transcript = await store.create_session("query")
    await store.update_session_metadata(
        sid_title,
        title="Redis caching strategy",
        summary="Picking a cache layer.",
        transcript="discussed several options at length",
    )
    await store.update_session_metadata(
        sid_transcript,
        title="Weekend trip planning",
        summary="Where to go and what to pack.",
        transcript="Redis came up briefly as an aside",
    )
    results = await store.search_sessions("Redis")
    assert [r["session_id"] for r in results] == [sid_title, sid_transcript]


async def test_search_sessions_transcript_fallback(store):
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Project planning",
        summary="High-level roadmap discussion.",
        transcript="we also considered using Redis for caching",
    )
    results = await store.search_sessions("Redis")
    assert len(results) == 1
    assert results[0]["session_id"] == sid


async def test_search_sessions_no_match(store):
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Cooking tips",
        summary="How to make pasta.",
        transcript="pasta water",
    )
    results = await store.search_sessions("blockchain")
    assert results == []


async def test_search_sessions_empty_query_returns_empty(store):
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid, title="Something", summary="Stuff.", transcript="things"
    )
    results = await store.search_sessions("")
    assert results == []


@pytest.mark.parametrize(
    "query",
    [
        "todo-app",
        "Supabase's schema",
        "e.g. todo",
        "notes/ideas todo",
        "c++",
        "50% off",
        "AND",
        "todo OR",
        "what about NOT this",
        "— todo",
    ],
)
async def test_search_sessions_treats_everyday_speech_literally(store, query):
    """Transcripts are full of characters that are FTS5 query syntax when
    unquoted. Each of these raised sqlite3.OperationalError before words
    were quoted — and a raising list_sessions used to break the session."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Todo app planning",
        summary="Supabase's schema for the todo-app, e.g. notes/ideas.",
        transcript="c++ and 50% off",
    )
    results = await store.search_sessions(query)
    assert isinstance(results, list)


async def test_search_sessions_matches_hyphenated_and_possessive_words(store):
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid,
        title="Todo app planning",
        summary="Supabase's schema for the todo-app.",
        transcript="",
    )
    for query in ["todo-app", "Supabase's schema", "todo app"]:
        results = await store.search_sessions(query)
        assert [r["session_id"] for r in results] == [sid], query


async def test_search_sessions_requires_every_word(store):
    """Quoting keeps FTS5's implicit AND between words."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid, title="Todo app", summary="Planning.", transcript=""
    )
    assert await store.search_sessions("todo app") != []
    assert await store.search_sessions("todo blockchain") == []


async def test_punctuation_only_query_falls_back_to_the_date_listing(store):
    """A stray "?" or "—" alone carries no search terms; with a date range
    it should list by date, as it did when operators were stripped."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid, title="Todo app", summary="Planning.", transcript=""
    )
    results = await store.search_sessions("— ?", since="2000-01-01T00:00:00+00:00")
    assert [r["session_id"] for r in results] == [sid]


async def test_search_sessions_strips_fts_operators(store):
    """Query characters like * " : ^ must not cause an FTS5 syntax error."""
    sid = await store.create_session("query")
    await store.update_session_metadata(
        sid, title="Supabase chat", summary="Database discussion.", transcript="schema"
    )
    # These would explode if passed raw to FTS5.
    for query in ["supabase*", '"supabase"', "title:supabase", "^supabase"]:
        results = await store.search_sessions(query)
        assert isinstance(results, list), (
            f"query {query!r} raised instead of returning list"
        )


async def test_search_sessions_respects_limit(store):
    for i in range(6):
        sid = await store.create_session("query")
        await store.update_session_metadata(
            sid,
            title=f"Session {i}",
            summary="about widgets and gadgets",
            transcript="widgets",
        )
    results = await store.search_sessions("widgets", limit=3)
    assert len(results) <= 3


async def test_search_sessions_date_only_includes_unfinalized(tmp_path, store):
    """Date-only queries hit the base sessions table, so sessions that
    haven't been summarized into sessions_fts yet still match."""
    sid = await store.create_session("query")
    await store.persist_turn(sid, "user", "hello")
    last_active = (await store.get_session(sid))["last_active"]
    # Bracket the actual last_active timestamp.
    results = await store.search_sessions(since=last_active[:10] + "T00:00:00+00:00")
    assert any(r["session_id"] == sid for r in results)


async def test_search_sessions_date_range_filters(store):
    """`since` and `until` form a half-open range against last_active."""
    sid = await store.create_session("query")
    await store.persist_turn(sid, "user", "hi")
    la = (await store.get_session(sid))["last_active"]

    in_range = await store.search_sessions(
        since="1970-01-01T00:00:00+00:00",
        until="2999-01-01T00:00:00+00:00",
    )
    assert any(r["session_id"] == sid for r in in_range)

    out_of_range = await store.search_sessions(
        since="1970-01-01T00:00:00+00:00",
        until="1971-01-01T00:00:00+00:00",
    )
    assert all(r["session_id"] != sid for r in out_of_range)
    # `until` is exclusive — using last_active itself excludes the session.
    excluded = await store.search_sessions(since="1970-01-01T00:00:00+00:00", until=la)
    assert all(r["session_id"] != sid for r in excluded)


async def test_search_sessions_query_and_date_intersect(store):
    sid_match = await store.create_session("query")
    sid_other = await store.create_session("query")
    await store.update_session_metadata(
        sid_match, title="Supabase plan", summary="schema", transcript="t"
    )
    await store.update_session_metadata(
        sid_other, title="Supabase notes", summary="more", transcript="t"
    )
    # No bound that would exclude the rows: both should match the query.
    both = await store.search_sessions("supabase", since="1970-01-01T00:00:00+00:00")
    assert {r["session_id"] for r in both} == {sid_match, sid_other}
    # Tight `until` excludes everything, even though the query matches.
    none = await store.search_sessions(
        "supabase",
        since="1970-01-01T00:00:00+00:00",
        until="1971-01-01T00:00:00+00:00",
    )
    assert none == []


async def test_search_sessions_no_args_returns_empty(store):
    sid = await store.create_session("query")
    await store.update_session_metadata(sid, title="t", summary="s", transcript="x")
    assert await store.search_sessions() == []


def test_default_db_path_follows_xdg(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    path = default_db_path()
    assert path.name == "meeko.db"
    assert path.parent.name == "meeko"
    assert path.parent.parent == Path.home() / ".local" / "share"


def test_default_db_path_honors_xdg_data_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_db_path() == tmp_path / "meeko" / "meeko.db"


def test_default_db_path_ignores_relative_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch,
):
    # Per the XDG spec, a relative $XDG_DATA_HOME is invalid; fall back.
    monkeypatch.setenv("XDG_DATA_HOME", "relative/data")
    assert default_db_path() == Path.home() / ".local" / "share" / "meeko" / "meeko.db"
