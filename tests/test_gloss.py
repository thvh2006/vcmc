import json
from types import SimpleNamespace

import pytest

from vcmc.rag.gloss import _norm_numbers, claude_translation, key_facts


@pytest.mark.parametrize("quote,expected", [
    ("2. Tỷ lệ khấu trừ tối đa đối với tài sản bảo đảm được xác định như sau: h) Bất động sản: 50%;",
     "Maximum collateral deduction rate · Real estate: 50%"),
    ("c) Nhóm 3 (Nợ dưới tiêu chuẩn) bao gồm: (i) Khoản nợ quá hạn từ 91 ngày đến 180 ngày, trừ khoản nợ quy định "
     "tại khoản 3 Điều này;", "Group 3 (Substandard) · 91 to 180 days past due · exceptions apply (see source)"),
    ("- Phân loại vào nhóm 3 nếu quá hạn dưới 30 ngày; - Phân loại vào nhóm 4 nếu quá hạn từ 30 ngày đến dưới 90 ngày;",
     "Group 3 if past due under 30 days · Group 4 if past due 30 to under 90 days"),
    ("trong thời gian tối thiểu 03 (ba) tháng đối với nợ trung hạn, dài hạn, 01 (một) tháng đối với nợ ngắn hạn",
     "3 months of full repayment (medium/long-term loans) · 1 month of full repayment (short-term loans)"),
    ("Ngân hàng phải báo cáo kết quả phân loại nợ.", None),
])
def test_key_facts(quote, expected):
    assert key_facts(quote) == expected


def test_khau_tru_is_not_read_as_except():
    assert "exceptions" not in key_facts("Tỷ lệ khấu trừ tối đa đối với tài sản bảo đảm: h) Bất động sản: 50%;")


def test_key_facts_never_show_a_number_missing_from_the_source():
    from vcmc.rag.parse import load_corpus
    for c in load_corpus():
        kf = key_facts(c.text)
        if kf:
            assert _norm_numbers(kf) <= _norm_numbers(c.text), (c.id, kf)


def _client(reply):
    msg = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=reply)])
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))


def test_claude_translation_accepted_only_when_numbers_match():
    q = "h) Bất động sản: 50%; i) Các loại tài sản bảo đảm khác: 30%."
    assert claude_translation(q, client=_client("h) Real estate: 50%; i) Other collateral: 30%.")).startswith("h)")
    assert claude_translation(q, client=_client("h) Real estate: 60%; i) Other collateral: 30%.")) is None
    assert claude_translation(q, client=_client("Real estate: 50%.")) is None          # dropped a number


def test_no_key_means_no_translation(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert claude_translation("Nhóm 3: 20%") is None


def test_api_policy_returns_english_key_facts():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from vcmc.api.main import app
    r = TestClient(app).post("/policy/query", json={"query": "What is the maximum collateral deduction rate for real "
                                                          "estate?"}).json()
    # v8: the table's statement when the structured lookup answers, else the deterministic key facts
    assert r["citations"][0]["english_key_facts_unofficial"] in ("Maximum deduction rate, real estate: 50%",
                                                                 "Maximum collateral deduction rate · Real estate: 50%")
    json.dumps(r)
