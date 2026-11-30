"""Append-only, hash-chained JSONL audit log. Each record stores the hash of the previous one, so any edit or
deletion of an earlier line breaks verification. Not a security boundary; it makes tampering detectable."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def _h(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _last_hash(self) -> str:
        recs = self.records()
        return recs[-1]["hash"] if recs else GENESIS

    def append(self, event: str, payload: dict, case_id: str | None = None) -> dict:
        body = {"seq": len(self.records()), "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "event": event, "case_id": case_id, "payload": payload, "prev_hash": self._last_hash()}
        rec = {**body, "hash": _h(body)}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    def verify(self) -> tuple[bool, str]:
        return verify_records(self.records())

    def head(self) -> str:
        """Hash of the last record: noting it lets anyone later prove an exported copy is complete and unaltered."""
        return self._last_hash()

    def export_text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def for_case(self, case_id: str) -> list[dict]:
        return [r for r in self.records() if r.get("case_id") == case_id]


def verify_text(text: str) -> tuple[bool, str, int, str]:
    """Verify an exported JSONL log. Returns (ok, message, n_records, head_hash)."""
    try:
        recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError as ex:
        return False, f"not valid JSONL ({ex.msg})", 0, ""
    ok, msg = verify_records(recs)
    return ok, msg, len(recs), (recs[-1].get("hash", "") if recs else GENESIS)


def verify_records(records: list[dict]) -> tuple[bool, str]:
    prev = GENESIS
    for i, r in enumerate(records):
        if not isinstance(r, dict) or "hash" not in r or "prev_hash" not in r:
            return False, f"record {i} is not an audit record"
        body = {k: v for k, v in r.items() if k != "hash"}
        if r["prev_hash"] != prev:
            return False, f"chain broken at seq {i}"
        if _h(body) != r["hash"]:
            return False, f"record {i} modified"
        prev = r["hash"]
    return True, "ok"
