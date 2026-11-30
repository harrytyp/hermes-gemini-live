"""One call, recorded — so "it said something went wrong" has an answer afterwards.

The relay keeps the spoken words only as a rolling, capped window (what a delegated task
travels with), and nothing at all about what happened between them: which model was dialled,
whether a tool call went out, whether Hermes refused it, when the socket changed. After a call
that produced a wrong answer, that is exactly the evidence there is none of.

This journal is append-only JSONL, one file per call, bounded so a broken call cannot fill the
disk, and written from the relay's own loop — it never raises, because a diagnostic that can
end a call is worse than no diagnostic.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

#: Hard cap per call. A ten-minute call writes far less than this; the cap only exists so a
#: runaway loop cannot fill a disk.
MAX_BYTES = 4 * 1024 * 1024
#: Frames of the same kind that arrive faster than this collapse into a count instead of a
#: line each — audio and transcription deltas would otherwise write hundreds of lines a second.
_COALESCE = {"audio", "in_text", "out_text", "usage"}


class CallJournal:
    """Append-only record of one call: what was said, what was tried, what failed.

    ``path=None`` disables it entirely (the panel's "off" setting), and every write is
    best-effort — the call must survive a full disk, a locked file or a bad path.
    """

    def __init__(self, path: Path | str | None, *, model: str = "") -> None:
        self.path = Path(path) if path else None
        self.model = model
        self._handle = None
        self._written = 0
        self._failed = False
        self._coalesce_kind = ""
        self._coalesce_at = 0.0
        self._coalesce_count = 0
        self._started = time.time()

    # ── lifecycle ────────────────────────────────────────────────────────────
    def open(self) -> "CallJournal":
        if self.path is None:
            return self
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")
        except OSError as exc:
            self._failed = True
            logger.info("hermes-gemini-live: call journal unavailable (%s)", type(exc).__name__)
        return self

    def close(self) -> None:
        self.flush()
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None

    # ── writing ──────────────────────────────────────────────────────────────
    def event(self, kind: str, **fields) -> None:
        """One line. ``kind`` names what happened; ``fields`` carries the detail."""
        if self.path is None or self._failed:
            return
        record = {"t": round(time.time() - self._started, 3), "kind": kind}
        if self.model:
            record["model"] = self.model
        record.update({key: value for key, value in fields.items() if value not in (None, "")})
        self._write(record)

    def frame(self, kind: str, **fields) -> None:
        """A relay frame, coalesced: repetition becomes a count, not a line each."""
        if self.path is None or self._failed:
            return
        now = time.monotonic()
        if (kind in _COALESCE and kind == self._coalesce_kind
                and now - self._coalesce_at < 5.0):
            self._coalesce_count += 1
            self._coalesce_at = now
            return
        self._flush_coalesced()
        if kind in _COALESCE:
            self._coalesce_kind = kind
            self._coalesce_at = now
            self._coalesce_count = 1
        self.event(f"frame:{kind}", **fields)

    def _flush_coalesced(self) -> None:
        if self._coalesce_kind and self._coalesce_count > 1:
            self.event(f"frame:{self._coalesce_kind}:repeated", count=self._coalesce_count)
        self._coalesce_kind = ""
        self._coalesce_count = 0

    def flush(self) -> None:
        self._flush_coalesced()
        if self._handle is not None:
            try:
                self._handle.flush()
            except OSError:
                pass

    def _write(self, record: dict) -> None:
        if self._handle is None:
            self.open()
            if self._handle is None:
                return
        if self._written > MAX_BYTES:
            return
        try:
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            self._handle.write(line + "\n")
            self._written += len(line) + 1
        except (OSError, TypeError, ValueError) as exc:
            # A journal that breaks is a journal that stops; it must never break the call.
            self._failed = True
            logger.info("hermes-gemini-live: call journal write failed (%s)",
                        type(exc).__name__)


def journal_path(directory: Path, call_id: str) -> Path:
    """``<plugin-data>/hermes-gemini-live/calls/<call>.jsonl``, next to the task boards."""
    safe = "".join(ch for ch in (call_id or "call") if ch.isalnum() or ch in "-_") or "call"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return directory / f"{stamp}_{safe}.jsonl"
