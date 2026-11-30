"""Parse Vietnamese legal / policy text into Chương > Điều > Khoản > Điểm and chunk it (plan §20.1).

Chunk = one Khoản (with its Điều title). A Khoản longer than MAX_CHARS that has Điểm is split into one chunk per
Điểm, each prefixed with the Khoản lead-in. An Điều without Khoản is one chunk.
Chunk ids: "<DOC>:D<article>.K<clause>[.<point>]", e.g. "TT31_2024:D10.K1.b". Tools cite the same ids.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from vcmc.config import ROOT
from vcmc.rag.text import nfc

MAX_CHARS = 1200
RE_CHUONG = re.compile(r"^(?:Chương|Chapter)\s+([IVXLC]+)\b")
RE_DIEU = re.compile(r"^\s*(?:Điều|Article)\s+(\d+)\.\s*(.*)$")
RE_KHOAN = re.compile(r"^(\d+)\.\s+(.*)$")
RE_DIEM = re.compile(r"^([a-zđ])\)\s+(.*)$")
NOISE = [re.compile(r"EMBED Equation\.DSMT4"), re.compile(r"^\s*PAGE\s+\d+.*$"), re.compile(r"^\s*CÔNG BÁO/.*$")]


@dataclass
class Chunk:
    id: str
    doc_id: str
    article: int
    article_title: str
    clause: int | None
    point: str | None
    chapter: str | None
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        s = f"{self.meta.get('short', self.doc_id)}, Art. {self.article}"
        if self.clause is not None:
            s += f"({self.clause})"
        if self.point:
            s += f"({self.point})"
        return s

    def as_dict(self) -> dict:
        return {**asdict(self), "label": self.label}


def _clean(lines: list[str]) -> list[str]:
    out = []
    for ln in lines:
        ln = nfc(ln).replace(" ", " ").replace("\t", " ").rstrip()
        for pat in NOISE:
            ln = pat.sub("", ln)
        if ln.strip():
            out.append(ln.strip())
    return out


def parse_document(text: str, doc_id: str, meta: dict | None = None) -> list[Chunk]:
    meta = meta or {}
    lines = _clean(text.splitlines())
    articles: list[dict] = []
    chapter = None
    cur = None
    for ln in lines:
        m = RE_CHUONG.match(ln)
        if m:
            chapter = m.group(1)
            continue
        m = RE_DIEU.match(ln)
        if m:
            cur = {"n": int(m.group(1)), "title": m.group(2).strip(), "chapter": chapter, "body": []}
            articles.append(cur)
            continue
        if cur is not None:
            if re.match(r"^(TM\.|KT\.|Nơi nhận)", ln):   # signature block ends the last article
                cur = None
                continue
            cur["body"].append(ln)
    chunks: list[Chunk] = []
    for a in articles:
        word = "Article" if meta.get("language") == "en" else "Điều"
        head = f"{word} {a['n']}. {a['title']}"
        clauses: list[dict] = []
        intro: list[str] = []
        for ln in a["body"]:
            m = RE_KHOAN.match(ln)
            if m:
                clauses.append({"n": int(m.group(1)), "lines": [ln]})
            elif clauses:
                clauses[-1]["lines"].append(ln)
            else:
                intro.append(ln)
        if not clauses:
            chunks.append(Chunk(f"{doc_id}:D{a['n']}", doc_id, a["n"], a["title"], None, None, a["chapter"],
                                "\n".join([head] + intro), dict(meta)))
            continue
        for c in clauses:
            body = "\n".join(c["lines"])
            points: list[dict] = []
            lead: list[str] = []
            for ln in c["lines"]:
                m = RE_DIEM.match(ln)
                if m:
                    points.append({"p": m.group(1), "lines": [ln]})
                elif points:
                    points[-1]["lines"].append(ln)
                else:
                    lead.append(ln)
            base = [head] + (intro if c is clauses[0] and intro else [])
            if len(body) > MAX_CHARS and points:
                for p in points:
                    chunks.append(Chunk(f"{doc_id}:D{a['n']}.K{c['n']}.{p['p']}", doc_id, a["n"], a["title"],
                                        c["n"], p["p"], a["chapter"], "\n".join([head] + lead + p["lines"]),
                                        dict(meta)))
            else:
                chunks.append(Chunk(f"{doc_id}:D{a['n']}.K{c['n']}", doc_id, a["n"], a["title"], c["n"], None,
                                    a["chapter"], "\n".join(base + c["lines"]), dict(meta)))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate chunk ids in {doc_id}: {dup[:5]}")
    return chunks


def load_corpus(root: Path | None = None) -> list[Chunk]:
    root = root or ROOT / "data" / "policy"
    spec = yaml.safe_load((root / "corpus.yaml").read_text(encoding="utf-8"))
    out = []
    for d in spec["documents"]:
        meta = {k: d.get(k) for k in ("short", "title", "status", "status_note", "effective", "source_url", "kind",
                                      "language")}
        chunks = parse_document((root / d["file"]).read_text(encoding="utf-8"), d["id"], meta)
        for prefix, by in (d.get("amended_clauses") or {}).items():
            for c in chunks:
                if c.id == prefix or c.id.startswith(prefix + "."):
                    c.meta = {**c.meta, "status": "superseded", "superseded_by": by,
                              "status_note": f"Replaced by Circular 37/2025 ({by}), in force from 1 Nov 2025. "
                                             "Cite the amending provision instead."}
        out += chunks
    return out


def chunk_by_id(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {c.id: c for c in chunks}


def resolve_citation(cid: str, by_id: dict[str, Chunk]) -> Chunk | None:
    """Map a citation id to the chunk containing it: exact id, else drop the point (".b"), else the article."""
    if cid in by_id:
        return by_id[cid]
    parts = cid.split(".")
    while len(parts) > 1:
        parts = parts[:-1]
        if ".".join(parts) in by_id:
            return by_id[".".join(parts)]
    doc, _, rest = cid.partition(":")
    art = rest.split(".")[0]
    return by_id.get(f"{doc}:{art}")
