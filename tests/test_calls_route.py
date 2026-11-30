"""Reading a call back: the panel's summary of a journal.

The route exists because the evidence is useless if only its author can read it. These tests
pin the answers a person actually asks for after a strange call: what did I say, what did it
answer, did it try to hand anything to Hermes, and why did it stop.
"""

from __future__ import annotations

import json

from dashboard import plugin_api


def _write(directory, name, rows):
    path = directory / name
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _call(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(plugin_api.session_log, "calls_dir", lambda: tmp_path)
    return plugin_api._summarise_call(_write(tmp_path, "c.jsonl", rows))


def test_a_call_reads_back_as_what_was_asked_and_answered(tmp_path, monkeypatch):
    summary = _call(tmp_path, monkeypatch, [
        {"t": 0.0, "kind": "call_open", "model": "m", "profile": "default"},
        {"t": 5.5, "kind": "frame:in_text", "text": "Was ist der Preis?"},
        {"t": 6.1, "kind": "frame:out_text", "text": "Der Preis"},
        {"t": 6.3, "kind": "frame:out_text", "text": "liegt bei 20 Euro."},
        {"t": 9.0, "kind": "call_end", "reason": "browser closed the call", "audio_frames": 74},
    ])
    assert summary["asked"] == "Was ist der Preis?"
    assert summary["answered"] == "Der Preis liegt bei 20 Euro."
    assert summary["ended_because"] == "browser closed the call"
    assert summary["audio_frames"] == 74
    assert summary["model"] == "m"


def test_a_tool_call_is_visible_even_when_it_was_refused(tmp_path, monkeypatch):
    # The question behind all of this: "did anything reach Hermes?"
    summary = _call(tmp_path, monkeypatch, [
        {"t": 1.0, "kind": "call_open"},
        {"t": 4.0, "kind": "tool_call", "name": "hermes_task", "task": "suche den Preis"},
        {"t": 9.0, "kind": "call_end", "reason": "no note queue; result unspoken"},
    ])
    assert summary["tool_calls"] == [{"name": "hermes_task", "task": "suche den Preis"}]


def test_a_model_switch_is_reported_not_hidden(tmp_path, monkeypatch):
    summary = _call(tmp_path, monkeypatch, [
        {"t": 0.0, "kind": "call_open"},
        {"t": 7.2, "kind": "model_switch", "away_from": "gemini-3.8-live", "reason": "silent"},
        {"t": 20.0, "kind": "call_end", "reason": "ended"},
    ])
    assert summary["switches"] == ["gemini-3.8-live -> silent"]


def test_a_torn_last_line_does_not_hide_the_call(tmp_path, monkeypatch):
    # The writer may be mid-line when the panel asks; a half-written row is not a broken call.
    path = _write(tmp_path, "c.jsonl", [
        {"t": 0.0, "kind": "call_open", "model": "m"},
        {"t": 5.0, "kind": "frame:in_text", "text": "hallo"},
    ])
    path.write_text(path.read_text(encoding="utf-8") + '{"t": 9.0, "kind": "call_', encoding="utf-8")
    monkeypatch.setattr(plugin_api.session_log, "calls_dir", lambda: tmp_path)
    summary = plugin_api._summarise_call(path)
    assert summary["asked"] == "hallo"
    assert summary["lines"] >= 2


def test_the_call_list_is_newest_first_and_bounded(tmp_path, monkeypatch):
    import asyncio
    import os
    import time
    for index in range(4):
        path = _write(tmp_path, f"call{index}.jsonl", [{"t": 0.0, "kind": "call_open"}])
        stamp = time.time() - (10 - index)
        os.utime(path, (stamp, stamp))
    monkeypatch.setattr(plugin_api.session_log, "calls_dir", lambda: tmp_path)
    result = asyncio.run(plugin_api.get_calls(limit=2))
    assert len(result["calls"]) == 2
    assert result["calls"][0]["file"] == "call3.jsonl"


def test_no_calls_is_an_empty_list_not_an_error(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setattr(plugin_api.session_log, "calls_dir", lambda: tmp_path)
    assert asyncio.run(plugin_api.get_calls(limit=5))["calls"] == []
