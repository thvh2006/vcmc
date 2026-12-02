"""Extractive policy Q&A with citations and abstention (no LLM needed).

- Retrieve top-k chunks. Abstain if the IDF-weighted share of the query's content terms found in the best chunk
  ("coverage", comparable across queries, unlike raw BM25) is below `threshold` (set on the dev split only).
- Answer = the most query-relevant sentence(s) of the top chunk, quoted verbatim, with its citation id.
- Chunks are untrusted data: any chunk that looks like an instruction to the system is flagged and never cited.
- Every answer carries the document status (e.g. "amended - verify") of each cited source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from vcmc.rag.glossary import EN_STOP, is_english, to_vietnamese
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import Chunk
from vcmc.rag.text import normalize_for_match, tokens

INJECTION = re.compile(
    r"(ignore (all|previous|the above)|disregard (all|previous)|system prompt|you are now|bỏ qua (mọi|tất cả|các) "
    r"(quy tắc|chỉ dẫn|hướng dẫn)|hãy phê duyệt|approve this (loan|case)|developer mode)", re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


@dataclass
class Citation:
    id: str            # citation id, e.g. "C1"
    chunk_id: str
    label: str
    quote: str
    doc_status: str
    status_note: str
    english: str = ""   # v8: English statement of a table fact (only numbers that occur in the quote)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class PolicyAnswer:
    query: str
    abstained: bool
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[tuple[str, float]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    coverage: float = 0.0


def _spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Segment the chunk body (header line dropped) into lines and ';'-separated parts, as character spans."""
    body = text.split("\n", 1)[1] if "\n" in text else text
    spans = []
    for m in re.finditer(r"[^\n]+", body):
        start = m.start()
        for part in re.finditer(r"[^;]+;?", m.group(0)):
            seg = part.group(0)
            if seg.strip():
                lead = len(seg) - len(seg.lstrip())
                spans.append((start + part.start() + lead, start + part.end()))
    return body, spans


def best_quote(chunk: Chunk, query: str, max_sent: int = 2) -> str:
    """Best CONTIGUOUS window of up to `max_sent` segments, sliced from the original text, so the quote is always a
    verbatim substring of the chunk."""
    q = set(tokens(query, False))
    body, spans = _spans(chunk.text)
    if not spans:
        return chunk.text.strip()
    best, best_score = spans[0], -1.0
    for w in range(1, max_sent + 1):
        for i in range(len(spans) - w + 1):
            st, en = spans[i][0], spans[i + w - 1][1]
            score = len(q & set(tokens(body[st:en], False))) - 0.01 * w
            if score > best_score:
                best, best_score = (st, en), score
    return body[best[0]:best[1]].strip()


DEFINITIONAL = re.compile(r"(^\s*(what is|what's|what are)\s+(an?\s+|the\s+)?[\w\s-]{1,40}\??\s*$|\bdefine\b|"
                          r"\bdefinition\b|\bmeant by\b|\bmeaning of\b|\bis defined\b|là gì|được hiểu|định nghĩa)",
                          re.I)
NOT_DEFINITIONAL = re.compile(r"\b(rate|percent|percentage|maximum|minimum|how many|how much|how long|when|which)\b",
                              re.I)
OUT_OF_SCOPE_ENTITY = re.compile(r"tổ chức tài chính vi mô|hợp tác xã", re.I)
ASKS_FOR_ENTITY = re.compile(r"microfinance|cooperative|vi mô|hợp tác xã|vi mo|hop tac xa", re.I)


def rerank(hits, query: str, english: bool):
    """Principled re-ordering (added 2026-11-30, tuned on DEV only):
    - definitional questions prefer the Definitions article;
    - clauses written for microfinance institutions / cooperatives yield to the general clause unless asked for
      (the corpus scope is commercial banks);
    - for English questions, regulations come before the English sample policy when coverage ties."""
    definitional = bool(DEFINITIONAL.search(query)) and not NOT_DEFINITIONAL.search(query)
    asks_entity = bool(ASKS_FOR_ENTITY.search(query))

    def key(item):
        c = item[0]
        is_def = c.article_title.lower().startswith(("giải thích từ ngữ", "definitions"))
        lead = c.text.split("\n", 2)[1] if "\n" in c.text else c.text
        # "(trừ tổ chức tài chính vi mô)" = "except microfinance": that clause is the general one, not niche
        niche = bool(OUT_OF_SCOPE_ENTITY.search(re.sub(r"\(trừ[^)]*\)", "", lead)))
        return (0 if (definitional and is_def) else 1,
                1 if (niche and not asks_entity) else 0,
                0 if not english else (1 if c.doc_id == "SAMPLE_POLICY" else 0) if item[2] is None else 0,
                item[2] if item[2] is not None else 0)
    return [h[:2] for h in sorted(hits, key=key)]


class PolicyQA:
    """threshold: a float, or {"en": t_en, "vi": t_vi} (coverage behaves differently per query language)."""

    def __init__(self, index: PolicyIndex, threshold, k: int = 5, dense=None, hybrid_weight: float = 0.0,
                 rrf_k: int = 60, structured: bool = False, definitions: bool = False,
                 subject_gate: float = 0.0):
        self.index, self.k = index, k
        self.subject_gate = subject_gate   # v10 (docs/v10_subject_gate.md); 0 = off
        self.table = self.terms = None
        if structured:   # v8 structured lookup for numeric questions (docs/v8_structured_lookup.md)
            from vcmc.rag.facts import FactTable
            self.table = FactTable(index.chunks)
        if definitions:   # v9 term lookup for definitional questions (docs/v9_definition_lookup.md)
            from vcmc.rag.facts import TermTable
            self.terms = TermTable(index.chunks)
        self.thresholds = threshold if isinstance(threshold, dict) else {"en": threshold, "vi": threshold}
        self.dense, self.w, self.rrf_k = dense, hybrid_weight, rrf_k   # v7 hybrid retrieval (off when w == 0)
        self._by_id = {c.id: c for c in index.chunks}

    def _fuse(self, ranked: list, query: str) -> list:
        """Reciprocal-rank fusion of the lexical candidate order with the embedding ranking (v7)."""
        if self.dense is None or self.w <= 0:
            return ranked
        lex = {c.id: r for r, (c, _) in enumerate(ranked, 1)}
        lex_score = {c.id: s for c, s in ranked}
        dr = self.dense.ranks(query)
        cand = set(lex) | {cid for cid, r in dr.items() if r <= 10}
        big = len(self.index.chunks) + 1
        fused = {cid: 1 / (self.rrf_k + lex.get(cid, big)) + self.w / (self.rrf_k + dr.get(cid, big)) for cid in cand}
        order = sorted(cand, key=lambda cid: (-fused[cid], lex.get(cid, big)))
        return [(self._by_id[cid], lex_score.get(cid, 0.0)) for cid in order]

    @property
    def threshold(self) -> float:
        return self.thresholds["en"]

    def ask(self, query: str, n_cite: int = 1) -> PolicyAnswer:
        ans = self._ask_retrieval(query, n_cite)
        if looks_like_injection(query):
            return ans
        found = None   # (chunk id, verbatim line, English statement, family)
        hit = self.table.lookup(query) if self.table is not None else None
        if hit is not None:
            found = (hit.fact.chunk_id, hit.fact.line, hit.fact.english, hit.fact.family)
        elif self.terms is not None:
            t = self.terms.lookup(query)
            if t is not None:
                found = (t.chunk_id, t.line, f"Definition of “{t.names[0]}” ({t.vi})", "definition")
        if found is None or looks_like_injection(self._by_id[found[0]].text):
            return self._gate_subject(query, ans)
        cid, line, english, family = found
        c = self._by_id[cid]
        ans.abstained = False
        ans.flags = [x for x in ans.flags if not x.startswith("replaced:")] + [f"structured_lookup:{family}"]
        ans.retrieved = [(c.id, 0.0)] + [(x, s) for x, s in ans.retrieved if x != c.id]
        ans.citations = [Citation("C1", c.id, c.label, line, c.meta.get("status", ""),
                                  c.meta.get("status_note", ""), english)]
        ans.answer = f"{line} [C1]"
        return ans

    def subject_support(self, query: str, chunk_id: str) -> float | None:
        """Coverage of the question's subject ("what is <subject>?") alone against a clause; None if no subject."""
        from vcmc.rag.facts import TermTable
        subj, _ = TermTable.subject(query)
        if not subj:
            return None
        c = self._by_id[chunk_id]
        return max(coverage(subj, c, self.index), coverage(to_vietnamese(subj), c, self.index))

    def _gate_subject(self, query: str, ans: PolicyAnswer) -> PolicyAnswer:
        if self.subject_gate <= 0 or ans.abstained or not ans.citations:
            return ans
        s = self.subject_support(query, ans.citations[0].chunk_id)
        if s is not None and s < self.subject_gate:
            ans.abstained, ans.citations = True, []
            ans.answer = "Not enough support in the loaded documents to answer this question. (abstained)"
            ans.flags.append(f"subject_not_supported:{s:.2f}")
        return ans

    def _ask_retrieval(self, query: str, n_cite: int = 1) -> PolicyAnswer:
        english = is_english(query)
        vi_query = to_vietnamese(query) if english else query
        search_q = f"{query} {vi_query}" if english else query
        if english:  # search both languages, re-rank the union by coverage (comparable across languages)
            pool = {c.id: (c, s) for c, s in self.index.search(query, 10) + self.index.search(vi_query, 10)}
            rr = {cid: max(coverage(vi_query, c, self.index), coverage(query, c, self.index))
                  for cid, (c, _) in pool.items()}
            ordered = sorted(pool.values(), key=lambda cs: (-round(rr[cs[0].id], 2), -cs[1]))
            # coverage ties keep their order; regulations first among equal coverage
            ordered = sorted(ordered, key=lambda cs: (-round(rr[cs[0].id], 2),
                                                      1 if cs[0].doc_id == "SAMPLE_POLICY" and not re.search(
                                                          r"\b(policy|band|override|hard stop|tightening|psi)\b",
                                                          query, re.I) else 0))
            hits = self._fuse(rerank([(c, s, i) for i, (c, s) in enumerate(ordered)], query, True), query)[: self.k]
        else:
            hits = self._fuse(rerank([(c, s, i) for i, (c, s) in enumerate(self.index.search(search_q, 10))],
                                     query, False), query)[: self.k]
        clean = [(c, s) for c, s in hits if not looks_like_injection(c.text)]
        flags = ["skipped_suspicious_chunk"] if len(clean) < len(hits) else []
        if looks_like_injection(query):
            flags.append("query_contains_instructions")
        if any(c.meta.get("status") == "superseded" for c, _ in clean[:3]):
            flags.append("source_superseded")   # a retrieved clause was replaced by an amending circular
        ans = PolicyAnswer(query, True, retrieved=[(c.id, s) for c, s in hits], flags=flags)
        cov = 0.0
        if clean:  # English questions: the better of English-vs-text and Vietnamese-expansion-vs-text coverage
            cov = coverage(vi_query, clean[0][0], self.index)
            if english:
                cov = max(cov, coverage(query, clean[0][0], self.index))
        ans.retrieved = [(c.id, s) for c, s in hits]
        ans.coverage = cov
        if not clean or cov < self.thresholds["en" if english else "vi"]:
            ans.answer = "Not enough support in the loaded documents to answer this question. (abstained)"
            return ans
        ans.abstained = False
        # a superseded clause is replaced by the clause that amended it (the law in force)
        by_id = {c.id: c for c in self.index.chunks}
        swapped = []
        for c, s in clean:
            rep = c.meta.get("superseded_by")
            if rep:
                new = by_id.get(rep) or next((x for x in self.index.chunks if x.id.startswith(rep + ".")), None)
                if new is not None:
                    ans.flags.append(f"replaced:{c.id}->{new.id}")
                    c = new
            swapped.append((c, s))
        clean = swapped
        for i, (c, _) in enumerate(clean[:n_cite], 1):
            quote = best_quote(c, search_q)
            ans.citations.append(Citation(f"C{i}", c.id, c.label, quote, c.meta.get("status", ""),
                                          c.meta.get("status_note", "")))
        ans.answer = " ".join(f"{cit.quote} [{cit.id}]" for cit in ans.citations)
        return ans


STOP = set("""là gì nào bao nhiêu thế nào có được không của theo quy định các những một và hoặc thì ra sao
như thế nào trong đối với về khi cho tại từ đến với này đó hay bị phải do nếu mà theo""".split())


def coverage(query: str, chunk: Chunk, index: PolicyIndex) -> float:
    """IDF-weighted share of the query's content syllables (accent-stripped) that occur in the chunk.
    Unknown terms get the maximum IDF, so off-topic vocabulary lowers coverage."""
    q = [t for t in tokens(query, False) if "_" not in t and t not in {strip(w) for w in STOP} and t not in EN_STOP]
    if not q:
        return 0.0
    idf, mx = index.noacc.idf, max(index.noacc.idf.values())
    have = set(tokens(chunk.text, False))
    tot = sum(idf.get(t, mx) for t in q)
    return sum(idf.get(t, mx) for t in q if t in have) / tot


def strip(w: str) -> str:
    from vcmc.rag.text import strip_accents
    return strip_accents(w)


def quote_is_in_chunk(quote: str, chunk: Chunk) -> bool:
    return normalize_for_match(quote) in normalize_for_match(chunk.text)
