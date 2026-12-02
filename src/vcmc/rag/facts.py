"""v8 structured lookup for numeric policy questions (protocol: docs/v8_structured_lookup.md).

The quantitative tables of the loaded regulations are parsed into typed rows. Values come from the text, and each
row keeps its clause id and the verbatim source line. A question is answered from the table only when it matches a
family AND every slot that family needs is found; otherwise `lookup` returns None and normal retrieval runs.

Families (scope fixed before scoring):
  dpd        Circular 31/2024 Art. 10(1)    days past due -> debt group
  cure       Circular 31/2024 Art. 10(2)    months of full repayment before moving to a lower group
  specific   Decree 86/2024 Art. 4(2)-(3)   specific provision rate by group (credit institution / microfinance)
  deduction  Decree 86/2024 Art. 6(2)       maximum collateral deduction rate by collateral type
  general    Decree 86/2024 Art. 7(1)-(2)   general provision rate (credit institution / microfinance)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from vcmc.rag.answer import DEFINITIONAL, NOT_DEFINITIONAL  # answer.py imports this module lazily: no cycle
from vcmc.rag.gloss import GROUP_NAME, _norm_numbers
from vcmc.rag.parse import Chunk


@dataclass
class Fact:
    family: str
    chunk_id: str
    line: str                      # verbatim line of the clause text (the quote)
    english: str = ""              # short English statement; only numbers that occur in `line`
    slots: dict = field(default_factory=dict)


@dataclass
class Hit:
    fact: Fact
    reason: str


GROUP_EN = {1: "Standard", 2: "Special mention", 3: "Substandard", 4: "Doubtful", 5: "Loss"}
DPD = re.compile(r"^\(i+\) Khoản nợ quá hạn (?:dưới (\d+) ngày|đến (\d+) ngày|từ (\d+) ngày đến (\d+) ngày|"
                 r"trên (\d+) ngày)")
RATE_LINE = re.compile(r"^([a-zđ])\) Nhóm (\d): (\d+(?:,\d+)?)%")
PCT = re.compile(r"(\d+(?:,\d+)?)%")


_C = ("local government bonds, government-guaranteed bonds, the lender's own bonds and negotiable instruments, "
      "deposits at other credit institutions")
ITEM_EN = {   # English names of the Decree 86 Art. 6(2) collateral rows, (item letter, line within the item)
    ("a", 0): "VND deposits and certificates of deposit at the lending institution itself",
    ("b", 0): "government bonds, gold bars, foreign-currency deposits at the lending institution itself",
    ("c", 1): _C + ", remaining term under 1 year", ("c", 2): _C + ", remaining term 1 to 5 years",
    ("c", 3): _C + ", remaining term over 5 years",
    ("d", 0): "listed securities issued by other credit institutions",
    ("đ", 0): "listed securities issued by companies (other than credit institutions)",
    ("e", 0): "unlisted securities and valuable papers issued by other credit institutions whose shares are listed",
    ("e", 1): "unlisted securities and valuable papers issued by other credit institutions whose shares are not listed",
    ("g", 0): "unlisted securities and valuable papers issued by companies whose shares are listed",
    ("g", 1): "unlisted securities and valuable papers issued by companies whose shares are not listed",
    ("h", 0): "real estate", ("i", 0): "other collateral"}


def _lines(c: Chunk) -> list[str]:
    return [ln.strip() for ln in c.text.split("\n") if ln.strip()]


def _checked(english: str, line: str) -> str:
    return english if _norm_numbers(english) <= _norm_numbers(line) else ""


def build_table(chunks: list[Chunk]) -> list[Fact]:
    by_id = {c.id: c for c in chunks}
    facts: list[Fact] = []
    for letter in "a b c d đ".split():   # Art. 10(1): days past due -> group
        c = by_id.get(f"TT31_2024:D10.K1.{letter}")
        if c is None:
            continue
        g = int(re.search(r"Nhóm (\d)", c.text).group(1))
        lines = _lines(c)
        head = next(i for i, x in enumerate(lines) if re.match(r"[a-zđ]\) Nhóm \d", x))
        for j, ln in enumerate(lines):
            m = DPD.match(ln)
            if not m:
                continue
            lt, upto, a, b, gt = m.groups()
            lo, hi = ((1, int(lt) - 1) if lt else (1, int(upto)) if upto else (int(a), int(b)) if a else
                      (int(gt) + 1, 10 ** 6))
            rng = (f"under {int(lt)} days" if lt else f"up to {int(upto)} days" if upto else
                   f"{int(a)} to {int(b)} days" if a else f"more than {int(gt)} days")
            quote = "\n".join(lines[head:j + 1])   # from the "x) Nhóm N (...)" heading: the group is in the quote
            facts.append(Fact("dpd", c.id, quote, _checked(f"Group {g} ({GROUP_EN[g]}): past due {rng}", quote),
                              {"group": g, "lo": lo, "hi": hi}))
    for letter, kind in (("a", "past_due"), ("b", "restructured")):   # Art. 10(2): months before moving down
        c = by_id.get(f"TT31_2024:D10.K2.{letter}")
        if c is None:
            continue
        ln = next((x for x in _lines(c) if re.search(r"\d+ \([^)]*\) tháng đối với nợ trung hạn", x)), None)
        if ln:
            m = re.search(r"(\d+) \([^)]*\) tháng đối với nợ trung hạn, dài hạn, (\d+) \([^)]*\) tháng đối với nợ "
                          r"ngắn hạn", ln)
            en = (f"{int(m.group(1))} months (medium/long-term loans), {int(m.group(2))} month (short-term loans) "
                  f"of full repayment" if m else "")
            facts.append(Fact("cure", c.id, ln, _checked(en, ln), {"kind": kind}))
    for k, inst in (("K2", "ci"), ("K3", "microfinance")):   # Decree 86 Art. 4: specific provision rates
        c = by_id.get(f"ND86_2024:D4.{k}")
        if c is None:
            continue
        lines = _lines(c)
        who = "microfinance institutions" if inst == "microfinance" else "credit institutions"
        facts.append(Fact("specific", c.id, lines[1], "", {"inst": inst, "group": None}))   # the clause lead-in
        for ln in lines:
            m = RATE_LINE.match(ln)
            if m:
                g = int(m.group(2))
                facts.append(Fact("specific", c.id, ln, _checked(
                    f"Specific provision rate, group {g} ({GROUP_EN[g]}), {who}: {m.group(3).replace(',', '.')}%",
                    ln), {"inst": inst, "group": g}))
    for c in chunks:   # Decree 86 Art. 6(2): maximum deduction rates
        m = re.fullmatch(r"ND86_2024:D6\.K2\.([a-zđ])", c.id)
        if not m:
            continue
        body = _lines(c)[2:]   # skip the article and clause headings
        for i, ln in enumerate(body):
            p = PCT.search(ln)
            # remaining-term bands of item c do not name the collateral: quote from the item lead-in
            quote = "\n".join(body[: i + 1]) if c.id.endswith(".c") else ln
            name = ITEM_EN.get((m.group(1), i), "")
            facts.append(Fact("deduction", c.id, quote, _checked(
                f"Maximum deduction rate, {name}: {p.group(1).replace(',', '.')}%", quote) if p and name else "",
                {"item": m.group(1), "line_no": i}))
    for k, inst in (("K1", "ci"), ("K2", "microfinance")):   # Decree 86 Art. 7: general provision
        c = by_id.get(f"ND86_2024:D7.{k}")
        if c is None:
            continue
        ln = _lines(c)[1]
        p = PCT.search(ln)
        who = "microfinance institutions" if inst == "microfinance" else "credit institutions"
        facts.append(Fact("general", c.id, ln, _checked(
            f"General provision, {who}: {p.group(1).replace(',', '.')}% of group 1 to 4 balances", ln) if p else "",
            {"inst": inst}))
    return facts


# ---- question slots -------------------------------------------------------------------------------------------
MICRO = re.compile(r"microfinance|vi mô|vi mo\b", re.I)
RESTRUCT = re.compile(r"restructur|reschedul|cơ cấu|co cau|extension|extended|gia hạn|term adjust", re.I)
DAYS = re.compile(r"(more than|over|above|greater than|trên|under|less than|below|fewer than|dưới|up to|đến)?\s*"
                  r"(\d+)(?:\s*(?:to|-|–|đến)\s*\d+)?\s*(?:days?|ngày)", re.I)
# Art. 10(1) excludes payments made on behalf under off-balance commitments ("trừ các khoản trả thay theo cam kết
# ngoại bảng"); those follow Art. 10(4). Added after the first scoring run (test Q10), from the clause text itself.
OFF_BALANCE = re.compile(r"off-balance|on behalf|trả thay|tra thay|ngoại bảng|ngoai bang|cam kết|commitment", re.I)
PAST_DUE = re.compile(r"overdue|past due|past-due|late|in arrears|quá hạn|qua han", re.I)
ASKS_GROUP = re.compile(r"\bgroup\b|nhóm|nhom|classif", re.I)
DEDUCT = re.compile(r"deduct|khấu trừ|khau tru", re.I)
GENERAL = re.compile(r"general provision|dự phòng chung|du phong chung", re.I)
PROVISION = re.compile(r"provision|dự phòng|du phong", re.I)
RATE_Q = re.compile(r"rate|percent|percentage|how much|tỷ lệ|ty le|bao nhiêu|mức", re.I)
MOVE_DOWN = re.compile(r"lower(?:-| )risk|lower group|move down|downgrad|upgrad|reclassif|thấp hơn|thap hon", re.I)
DURATION = re.compile(r"how long|how many months|months?|bao lâu|mấy tháng|bao nhiêu tháng|tháng", re.I)
SHORT = re.compile(r"short[- ]term|ngắn hạn", re.I)
LONG = re.compile(r"medium[- ]term|long[- ]term|trung hạn|dài hạn", re.I)
GROUP_WORDS = [(re.compile(p, re.I), g) for p, g in (
    (r"\bsub-?standard\b", 3), (r"\bspecial[- ]mention\b", 2), (r"\bdoubtful\b", 4), (r"\bloss\b", 5),
    (r"(?<!sub)(?<!sub-)\bstandard\b", 1))] + [(re.compile(re.escape(vi), re.I), i + 1)
                                              for i, vi in enumerate(GROUP_NAME)]


def _group(q: str) -> int | None:
    m = re.search(r"(?:group|nhóm|nhom)\s*(\d)\b", q, re.I)
    if m and 1 <= int(m.group(1)) <= 5:
        return int(m.group(1))
    for rx, g in GROUP_WORDS:
        if rx.search(q):
            return g
    return None


def _day_count(q: str) -> int | None:
    m = DAYS.search(q)
    if not m:
        return None
    op, n = (m.group(1) or "").lower(), int(m.group(2))
    if op in ("more than", "over", "above", "greater than", "trên"):
        return n + 1
    if op in ("under", "less than", "below", "fewer than", "dưới"):
        return max(1, n - 1)
    return n


def _collateral(q: str) -> tuple[str, int] | None:
    """(item letter of Decree 86 Art. 6(2), line within the item) for the collateral type named in the question."""
    low = q.lower()
    unlisted = re.search(r"unlisted|not listed|chưa (được )?niêm yết", low)
    listed = re.search(r"\blisted\b|niêm yết", low)
    ci_issuer = re.search(r"credit institution|\bbank\b|tổ chức tín dụng", low)
    company = re.search(r"compan|enterprise|corporat|business|doanh nghiệp", low)
    if re.search(r"securit|shares|stocks?\b|chứng khoán|giấy tờ có giá|valuable papers", low):
        if unlisted:
            # "...issued by a company whose shares are (not) listed": the issuer's own listing picks the line
            issuer_line = 1 if re.search(r"(shares|stock)s? (are |is )?not listed|unlisted (shares|issuer)|"
                                            r"chưa niêm yết cổ phiếu|without listed", low) else 0
            if ci_issuer and not company:
                return "e", issuer_line
            if company:
                return "g", issuer_line
            return None
        if listed:
            if ci_issuer and not company:
                return "d", 0
            if company:
                return "đ", 0
        return None
    if re.search(r"local government|government[- ]guaranteed|guaranteed by the government|chính quyền địa phương|"
                 r"được chính phủ bảo lãnh|negotiable instrument|công cụ chuyển nhượng", low):
        return "c", None
    if re.search(r"gold|vàng", low) or re.search(r"government bonds?|trái phiếu chính phủ", low):
        return "b", 0
    if re.search(r"deposit|savings|tiền gửi|tiết kiệm", low):
        if re.search(r"another|other (credit institution|bank)|khác phát hành", low):
            return "c", None
        if re.search(r"foreign currenc|ngoại tệ|usd|\beur\b", low):
            return "b", 0
        if re.search(r"dong|vnd|đồng", low):
            return "a", 0
        return None
    if re.search(r"real estate|property|properties|land|buildings?|bất động sản|bat dong san", low):
        return "h", 0
    if re.search(r"other (types of |kinds of )?collateral|tài sản bảo đảm khác", low):
        return "i", 0
    return None


def _remaining_term_line(q: str) -> int | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:years?|năm)", q, re.I)
    if not m:
        return None
    y = float(m.group(1))
    return 1 if y < 1 else 2 if y <= 5 else 3


class FactTable:
    def __init__(self, chunks: list[Chunk]):
        self.facts = build_table(chunks)

    def _find(self, family: str, **slots) -> Fact | None:
        for f in self.facts:
            if f.family == family and all(f.slots.get(k) == v for k, v in slots.items()):
                return f
        return None

    def lookup(self, q: str) -> Hit | None:
        inst = "microfinance" if MICRO.search(q) else "ci"
        if DEFINITIONAL.search(q) and not NOT_DEFINITIONAL.search(q):
            return None   # "what is a general provision?" asks for a definition, not a number
        if GENERAL.search(q) and RATE_Q.search(q):
            f = self._find("general", inst=inst)
            return Hit(f, "general provision") if f else None
        if DEDUCT.search(q):
            col = _collateral(q)
            if col is None:
                return None
            item, line = col
            if item == "c":   # line 0 is the item lead-in; lines 1-3 are the remaining-term bands
                line = _remaining_term_line(q)
            if line is None:   # item named but the sub-line is not determined: cite the item's first line
                cands = [f for f in self.facts if f.family == "deduction" and f.slots["item"] == item]
                return Hit(cands[0], f"collateral item {item}") if cands else None
            f = self._find("deduction", item=item, line_no=line)
            return Hit(f, f"collateral item {item}") if f else None
        if PROVISION.search(q) and not GENERAL.search(q) and (RATE_Q.search(q) or _group(q)):
            g = _group(q)
            f = self._find("specific", inst=inst, group=g)
            return Hit(f, "specific provision") if f else None
        if MOVE_DOWN.search(q) and DURATION.search(q) and (SHORT.search(q) or LONG.search(q) or
                                                          RESTRUCT.search(q) or PAST_DUE.search(q)):
            f = self._find("cure", kind="restructured" if RESTRUCT.search(q) else "past_due")
            return Hit(f, "repayment track record") if f else None
        if PAST_DUE.search(q) and ASKS_GROUP.search(q) and not RESTRUCT.search(q) and not OFF_BALANCE.search(q):
            d = _day_count(q)
            if d is None:
                return None
            cands = [f for f in self.facts if f.family == "dpd" and f.slots["lo"] <= d <= f.slots["hi"]]
            if not cands:
                return None
            f = min(cands, key=lambda f: f.slots["hi"] - f.slots["lo"])   # the narrowest range is the specific rule
            return Hit(f, f"{d} days past due")
        return None
