"""The call journal: the only record of what a call said and tried.

The case that produced this file: a call answered a question, then said "sorry, a system error
occurred", and nothing was ever handed to Hermes. Afterwards there was no evidence at all —
not what was asked, not what was answered, not whether a tool call went out. These tests keep
that from being true again.
"""

from __future__ import annotations

import json

from hermes_gemini_live import journal


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_every_event_lands_as_one_json_line(tmp_path):
    log = journal.CallJournal(tmp_path / "call.jsonl", model="m-1").open()
    log.event("call_open", profile="default", target="active_session")
    log.event("session_open", model="m-1", attempt=0)
    log.event("call_end", reason="browser closed the call", audio_frames=118)
    log.close()

    rows = _lines(tmp_path / "call.jsonl")
    assert [row["kind"] for row in rows] == ["call_open", "session_open", "call_end"]
    assert all("model" in row for row in rows), "the model must ride every line"
    assert rows[2]["audio_frames"] == 118


def test_the_spoken_words_are_kept_verbatim(tmp_path):
    # The single most useful line after a wrong answer: what was actually said.
    log = journal.CallJournal(tmp_path / "c.jsonl", model="m").open()
    log.frame("in_text", text="was ist der unterschied in features")
    log.frame("out_text", text="Der eine ist die Bibliothek, der andere der Dienst.")
    log.close()

    rows = [row for row in _lines(tmp_path / "c.jsonl") if "text" in row]
    assert rows[0]["text"] == "was ist der unterschied in features"
    assert "Bibliothek" in rows[1]["text"]


def test_a_fast_stream_collapses_into_a_counted_line(tmp_path):
    # Audio arrives ~10/s; one line per frame would bury the interesting events.
    log = journal.CallJournal(tmp_path / "c.jsonl", model="m").open()
    for _ in range(25):
        log.frame("audio")
    log.close()

    rows = _lines(tmp_path / "c.jsonl")
    kinds = [row["kind"] for row in rows]
    assert kinds.count("frame:audio") <= 2
    assert any(row["kind"] == "frame:audio:repeated" and row["count"] > 1 for row in rows)


def test_flush_makes_the_closing_line_the_last_line(tmp_path):
    log = journal.CallJournal(tmp_path / "c.jsonl", model="m").open()
    log.frame("audio")
    log.frame("audio")
    log.flush()
    log.event("call_end", reason="ended")
    log.close()

    assert _lines(tmp_path / "c.jsonl")[-1]["kind"] == "call_end"


def test_off_means_off(tmp_path):
    log = journal.CallJournal(None).open()
    log.event("call_open")
    log.frame("audio")
    log.close()
    assert list(tmp_path.iterdir()) == []


def test_a_broken_path_never_breaks_the_call(tmp_path):
    # A diagnostic that can end a call is worse than no diagnostic.
    log = journal.CallJournal(tmp_path / "nope" / "x" / "c.jsonl", model="m")
    target = tmp_path / "blocker"
    target.write_text("not a directory")
    log.path = target / "c.jsonl"
    log.open()
    log.event("call_open")   # must not raise
    log.close()


def test_the_file_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "MAX_BYTES", 500)
    log = journal.CallJournal(tmp_path / "c.jsonl", model="m").open()
    for index in range(200):
        log.event("frame:out_text", text="x" * 40, n=index)
    log.close()
    size = (tmp_path / "c.jsonl").stat().st_size
    assert size < 2000, f"the cap did not hold ({size} bytes)"


def test_journal_path_is_readable_and_unique_per_call(tmp_path):
    first = journal.journal_path(tmp_path, "local-abc/../x")
    second = journal.journal_path(tmp_path, "local-abc")
    assert first.name.endswith(".jsonl")
    assert "/" not in first.name and "\\" not in first.name
    assert first != second
