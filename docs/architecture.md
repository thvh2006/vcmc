# Architecture

## The one rule

**Numbers come from tools, not from the LLM.** The LLM writes sentences that contain placeholders (`{{F:pd_fin}}`, `{{C:c_debt}}`). A deterministic renderer fills in the values, and a deterministic verifier sits on the only path to the user.

```mermaid
flowchart LR
  subgraph Data
    US[US listed companies 1999-2018<br/>REAL, CC BY 4.0] --> FE[Point-in-time features<br/>feature_catalog_us.yaml]
    SIM[Simulator<br/>SYNTHETIC non-fin + facility] --> T2
  end
  FE --> T1[Tier 1 Financial PD<br/>GBM-monotone + Platt<br/>+ 30 bootstrap refits]
  T1 -- frozen logit --> T2[Tier 2 Facility PD<br/>LR on logits + facility<br/>SYNTHETIC]
  SIM --> NF[Tier 1 Non-fin PD<br/>OOF logits, SYNTHETIC] --> T2
  T2 --> DEC[Decision layer<br/>PD* = m/(m+LGD), interval rule<br/>strict rules, hard stops]
  T1 --> DEC
  subgraph Tools [Deterministic tools: pure functions]
    DEC
    DG[classify_debt_group<br/>TT 31/2024 Art. 10]
    PR[estimate_provision<br/>NĐ 86/2024 Art. 4, 6, 7]
    EX[explain_case<br/>TreeSHAP by concept group]
  end
  Tools --> L[(Fact ledger<br/>id, value, unit, tool, version,<br/>synthetic flag + citations)]
  subgraph RAG [Policy RAG]
    CORP[TT 31/2024, NĐ 86/2024,<br/>sample policy] --> P[Parse Điều/Khoản/Điểm] --> BM[BM25 accented + unaccented]
  end
  BM --> L
  L --> W{Writer}
  W -->|no key| TPL[Template memo]
  W -->|key| LLM[claude-opus-5-5<br/>structured JSON, placeholders only]
  TPL --> V[VERIFIER V1-V11]
  LLM --> V
  V -->|fail, retry with findings ≤ 2| LLM
  V -->|still failing| TPL
  V -->|pass| R[Renderer] --> UI[Streamlit / FastAPI]
  V -.-> A[(Hash-chained audit log)]
  DEC -.-> A
  OV[Human override<br/>direction matrix] --> A
```

## Layers and their contracts

| Layer | Code | Contract |
|---|---|---|
| Data | `src/vcmc/data/` | SHA-256-checked downloads; data contract; features use the same or earlier fiscal year only (future-canary test) |
| Models | `src/vcmc/models/` | Artifacts carry the feature-set hash; loading with a different feature set raises `FeatureSetMismatch` |
| Decision | `src/vcmc/decision/` | Pure functions; parameters only from `config.yaml` (hashed into every tool version and audit record) |
| Tools | `src/vcmc/tools/` | Same input → identical facts (tested); no tool writes state |
| RAG | `src/vcmc/rag/` | Chunk IDs = `DOC:D<art>.K<clause>[.<point>]`, shared with tool citations; injected-instruction chunks are never cited |
| Memo | `src/vcmc/memo/` | Ledger is the only interface to the LLM; nothing reaches the user without `verify()` passing |
| Audit | `src/vcmc/audit/` | Append-only JSONL with a hash chain; `verify()` detects edits and deletions; `verify_text()` checks an exported copy against its head hash. Storage is a local file (temporary on the hosted demo) |
| UI / API | `app/`, `src/vcmc/api/` | Thin layers over the same tools; no separate logic |

## Two LLM paths (plan §4b.6)

1. **Memo pipeline:** fixed steps chosen by code. Built and verified.
2. **Analyst agent** (`src/vcmc/agent/analyst.py`): Claude (`claude-opus-5-5`) on a manual tool-use loop, at most 8 steps, with the read-only tools `score_case`, `what_if`, `compare_cases`, `explain_drivers` and `policy_lookup`. Every tool output becomes call-suffixed ledger facts (`pd_facility@2`), and the answer must come through `final_answer` as placeholder sentences that pass the same verifier. A rule-based planner (not an LLM) runs the same harness without a key. Available in the app (tab 6) and at `POST /analyst`.
