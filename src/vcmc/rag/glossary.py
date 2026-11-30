"""English -> Vietnamese legal-term glossary so English questions can retrieve from the Vietnamese regulations.
Written from the corpus vocabulary (article titles and key terms). Longest phrase wins."""
from __future__ import annotations

import re

GLOSSARY = {
    "days past due": "ngày quá hạn", "past due": "quá hạn", "overdue": "quá hạn", "debt group": "nhóm nợ",
    "group": "nhóm", "loan": "khoản nợ", "loans": "khoản nợ", "debt": "nợ", "debts": "nợ",
    "classification": "phân loại", "classified": "phân loại", "classify": "phân loại", "bad debt": "nợ xấu",
    "non-performing": "nợ xấu", "npl": "nợ xấu", "ratio": "tỷ lệ", "rate": "tỷ lệ", "rates": "tỷ lệ",
    "specific provision": "dự phòng cụ thể", "general provision": "dự phòng chung", "provision": "dự phòng",
    "provisions": "dự phòng", "provisioning": "trích lập dự phòng", "collateral": "tài sản bảo đảm",
    "deduction": "khấu trừ", "deducted": "khấu trừ", "maximum": "tối đa", "real estate": "bất động sản",
    "government bond": "trái phiếu Chính phủ", "government bonds": "trái phiếu Chính phủ", "gold": "vàng miếng",
    "gold bar": "vàng miếng", "deposit": "tiền gửi", "deposits": "tiền gửi", "listed": "niêm yết",
    "securities": "chứng khoán", "restructured": "cơ cấu lại thời hạn trả nợ",
    "rescheduled": "cơ cấu lại thời hạn trả nợ",
    "restructuring": "cơ cấu lại thời hạn trả nợ", "term adjusted": "điều chỉnh kỳ hạn trả nợ",
    "adjusted": "điều chỉnh", "repayment term": "kỳ hạn trả nợ", "extended": "gia hạn nợ", "extension": "gia hạn nợ",
    "first time": "lần đầu", "first": "lần đầu", "second time": "lần thứ hai", "third time": "lần thứ ba",
    "interest": "lãi", "waived": "miễn", "reduced": "giảm", "unable to pay": "không đủ khả năng trả",
    "credit institution": "tổ chức tín dụng", "credit institutions": "tổ chức tín dụng",
    "microfinance": "tổ chức tài chính vi mô", "commercial bank": "ngân hàng thương mại",
    "commercial banks": "ngân hàng thương mại", "effective": "hiệu lực", "take effect": "hiệu lực",
    "replace": "thay thế hết hiệu lực", "replaces": "thay thế hết hiệu lực", "replaced": "thay thế hết hiệu lực",
    "internal credit rating": "xếp hạng tín dụng nội bộ", "credit rating": "xếp hạng tín dụng",
    "cic": "CIC", "off-balance": "cam kết ngoại bảng", "off-balance-sheet": "cam kết ngoại bảng",
    "commitment": "cam kết", "commitments": "cam kết", "guarantee": "bảo lãnh",
    "payment on behalf": "trả thay", "paid on behalf": "trả thay", "lower risk": "rủi ro thấp hơn",
    "higher risk": "rủi ro cao hơn", "qualitative": "định tính", "quantitative": "định lượng",
    "each month": "mỗi tháng", "monthly": "mỗi tháng", "report": "báo cáo", "shareholders": "Đại hội đồng cổ đông",
    "general meeting": "Đại hội đồng cổ đông", "risk handling council": "Hội đồng xử lý rủi ro",
    "council": "Hội đồng xử lý rủi ro", "written off": "xuất toán ngoại bảng", "write off": "xuất toán ngoại bảng",
    "years": "năm", "year": "năm", "zero": "bằng 0", "formula": "công thức", "doubtful": "nợ nghi ngờ",
    "substandard": "nợ dưới tiêu chuẩn", "special mention": "nợ cần chú ý", "standard": "đủ tiêu chuẩn",
    "loss": "khả năng mất vốn", "customer": "khách hàng", "customers": "khách hàng", "price": "giá",
    "value": "giá trị", "credit risk": "rủi ro tín dụng", "principle": "nguyên tắc", "principles": "nguyên tắc",
    "outstanding": "dư nợ", "recovered": "thu hồi", "recovery": "thu hồi", "days": "ngày", "day": "ngày",
    "more than": "trên", "less than": "dưới", "within": "trong thời hạn", "bank": "ngân hàng",
    "circular": "Thông tư", "decree": "Nghị định", "risk": "rủi ro", "use": "sử dụng", "handle": "xử lý",
    "member": "thành viên", "members": "thành viên", "conditions": "điều kiện", "condition": "điều kiện",
    "repaid": "trả đầy đủ", "repay": "trả nợ", "months": "tháng", "short-term": "ngắn hạn",
    "medium-term": "trung hạn", "long-term": "dài hạn", "overdue debt": "nợ quá hạn", "defined": "là",
    # added 2026-11-30 from DEV-split misses only
    "up to": "đến", "percentage": "tỷ lệ", "percent": "tỷ lệ", "required": "phải", "components": "gồm",
    "system": "hệ thống", "internal": "nội bộ", "taken as zero": "coi bằng 0", "as zero": "bằng 0",
    "interest waived": "miễn giảm lãi", "lower than": "thấp hơn", "provided by": "do cung cấp",
    "make up": "gồm", "consist of": "gồm", "includes": "bao gồm", "include": "bao gồm",
    "general provision rate": "dự phòng chung", "specific provision rate": "tỷ lệ trích lập dự phòng cụ thể",
}
EN_STOP = set("""what which is are the a an of for to in on by how does do can be it that this with from at as
much many long when who whose there any according per its their must should into after before under than
s what's isn't and or""".split())
_KEYS = sorted(GLOSSARY, key=len, reverse=True)
_VI_CHARS = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)


def is_english(q: str) -> bool:
    if _VI_CHARS.search(q):
        return False
    words = re.findall(r"[a-z']+", q.lower())
    return sum(w in EN_STOP for w in words) >= 2 or any(k in q.lower() for k in _KEYS if len(k) > 6)


def to_vietnamese(q: str) -> str:
    """Replace glossary phrases with Vietnamese; drop English stopwords; keep unknown words (they count as OOV)."""
    s = " " + q.lower() + " "
    for k in _KEYS:
        s = re.sub(rf"(?<![a-z]){re.escape(k)}(?![a-z])", f" {GLOSSARY[k]} ", s)
    return " ".join(w for w in s.split() if w.strip("?.,'") not in EN_STOP)
