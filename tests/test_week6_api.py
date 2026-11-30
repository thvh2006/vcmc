import glob
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from vcmc.config import ROOT
    if not (ROOT / "artifacts" / "production" / "bundle.pkl").exists():
        pytest.skip("production bundle not built")
    import vcmc.api.main as m
    from vcmc.audit.log import AuditLog
    log = AuditLog(tmp_path_factory.mktemp("audit") / "a.jsonl")
    m._audit = lambda: log
    return TestClient(m.app)


def case(name="borrower_delta"):
    return json.load(open(f"data/sample_cases/{name}.json"))


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_score_and_memo_are_verified(client):
    r = client.post("/score", json={"case": case()}).json()
    assert any(f["id"] == "decision_band" for f in r["facts"])
    m = client.post("/memo", json={"case": case()}).json()
    assert m["verified"] and "## Decision band" in m["markdown"] and "{{" not in m["markdown"]


def test_policy_query(client):
    a = client.post("/policy/query", json={"query": "Tỷ lệ khấu trừ tối đa đối với bất động sản"}).json()
    assert not a["abstained"] and a["citations"][0]["chunk_id"] == "ND86_2024:D6.K2.h"
    assert client.post("/policy/query", json={"query": "giá vàng hôm nay"}).json()["abstained"]


def test_override_rules_enforced_and_logged(client):
    c = case("borrower_delta")                       # hard stop: tax enforcement, band refer
    bad = client.post("/override", json={"case": c, "to_band": "approve", "user": "u1",
                                         "reason_code": "GROUP_SUPPORT"})
    assert bad.status_code == 409
    ok = client.post("/override", json={"case": c, "to_band": "decline", "user": "u1",
                                        "reason_code": "RISK_NOT_CAPTURED"})
    assert ok.status_code == 200
    a = client.get(f"/audit/{c['case_id']}").json()
    assert a["chain_ok"] and {"override", "override_rejected"} <= {r["event"] for r in a["records"]}


def test_bad_case_is_422(client):
    c = case()
    del c["financials"]["current"]["revenue"]
    assert client.post("/score", json={"case": c}).status_code == 422


def test_all_sample_cases_exist():
    assert len(glob.glob("data/sample_cases/*.json")) == 7


def test_analyst_endpoint(client):
    r = client.post("/analyst", json={"question": "Compare Alpha and Zeta"}).json()
    assert r["verified"] and r["tools"] == ["compare_cases"]


def test_audit_summary_and_export(client):
    client.post("/score", json={"case": case()})
    s = client.get("/audit").json()
    assert s["chain_ok"] and s["n_records"] >= 1 and len(s["head"]) == 64
    r = client.get("/audit/export.jsonl")
    assert r.status_code == 200
    from vcmc.audit.log import verify_text
    ok, _, n, head = verify_text(r.text)
    assert ok and n == s["n_records"] and head == s["head"]
