# Verifiable Credit Memo Copilot

**Corporate credit scoring + policy RAG + an LLM memo writer where every number in the memo traces back to a deterministic tool, and a verifier blocks anything it cannot trace.**

> ⚠️ **Demo / portfolio project. Not for real lending decisions.**
> - The financial PD is a *bankruptcy probability* for **US listed companies** (real data), not a Basel PD, and it does not represent Vietnamese borrowers.
> - The non-financial model, the facility model and all facility data are **SYNTHETIC**.
> - The regulations are Vietnamese (Circular 31/2024 with its amendment Circular 37/2025, Decree 86/2024), quoted in the original. A legal reviewer should sign off before any client demo.
>
> Full list: [docs/limitations.md](docs/limitations.md).

## Why it's different

LLMs make up numbers. Here the LLM **never types a digit**. It writes sentences with placeholders (`{{F:pd_fin}}`, `{{C:c_debt}}`) that point to a **fact ledger** built by deterministic tools. A **verifier** with 12 checks sits on the only path to the user. Anything that fails is retried with the verifier's findings (up to twice), then replaced by a deterministic template memo.

```
case → tools (PD models, decision rules, debt classification, provisioning, SHAP) → fact ledger ← policy RAG citations
     → writer (Claude or template, placeholders only) → VERIFIER → renderer → memo + hash-chained audit log
```

## Results (all from one `make all` run, 277 tests passing)

| Area | Result |
|---|---|
| Financial PD, **real data, out-of-time 2015–2018** | AUC **0.886** [0.852, 0.915] vs 0.865 for logistic regression; slope 1.05; with sector calibration AUC 0.895 |
| Two-tier stacking (SYNTHETIC, true PD known) | AUC 0.854 vs oracle 0.891; leaky stacking spotted by calibration (slope 0.77), not by AUC |
| Decision bands | default rate rises by band: real 0.2% / 4.0% / 16.8% (approve / refer / decline) |
| Policy RAG (64-question gold set, English) | Recall@3 0.86; citation accuracy 87% when answered; **100% abstention** on out-of-scope and injection questions |
| Numeric policy questions (structured lookup, v8; fresh 33-question set) | end-to-end correct 0.45 → **0.94**; every number is quoted verbatim from the clause |
| Definitional policy questions (term lookup, v9; fresh 27-question set) | end-to-end correct 0.26 → **0.93** |
| Verifier red-team | **322 corrupted memos, 100% caught** across all 16 error types; **0 false rejects** on 147 clean memos |
| Lying-LLM simulation | memo contamination **76% → 0%** after the verifier |
| Analyst agent (harness, rule-based planner) | 30/30 right tool; 29/30 verified answers, 1 correct fallback; no write tools |

Details: [validation report](docs/validation_report.md) · [model card](docs/model_card.md) · [monitoring plan](docs/monitoring_plan.md) · [architecture](docs/architecture.md)

### Things the evaluation found (kept, not hidden)
- The public US dataset's label is **company-level** (every year of an eventually-bankrupt firm is marked "failed"). A one-year label was derived.
- **40% of US firm-years break accounting identities:** a thousands separator was read as a decimal point. A point-in-time repair fixed 96% of them but *lowered* the tree model's validation AUC, so it was not adopted ([experiment](docs/v3_repair_experiment.md)).
- **Market value was recorded in millions in about 77% of rows** (other items in thousands). Normalising it per row was adopted as feature set v4: out-of-time AUC 0.872 → 0.886, and logistic regression 0.789 → 0.865 ([experiment](docs/v4_market_value.md)).
- **Mining bankruptcies in 2015–16 were under-predicted about 3×.** A sector calibration fitted on 2012–14 was adopted (AUC 0.886 → 0.895) but closes only part of that gap ([validation report §2.1](docs/validation_report.md)).
- **Circular 37/2025 leaves the debt-group rules (Art. 10) unchanged.** The amended clauses are replaced automatically in answers.
- The plan assumed the Polish "1-year" file was `1year.arff`; it is actually `5year.arff`.
- **Leaky stacking does not raise test AUC.** It shows up in calibration.
- A leverage shock **did not trip the score-PSI alert**, so monitoring adds feature-PSI and mean-PD triggers.

## Live demo

**https://vcmc-credit-memo.streamlit.app** (no-key template mode; Streamlit Community Cloud, may sleep when idle)

## Run

```bash
make setup    # Python 3.9+ virtualenv with pinned deps
make all      # download data (SHA-256 checked), run every evaluation, build models, run tests (~15 min)
make app      # Streamlit UI  → http://localhost:8501
make api      # FastAPI       → http://localhost:8000/docs
```

No API key is needed: without one, the app writes memos with the deterministic template. For LLM mode, set `ANTHROPIC_API_KEY` (model `claude-opus-5-5`), then run the smoke test `python -m eval.real_llm_smoke --n 20`. Docker and hosting: [docs/deploy.md](docs/deploy.md).

### App tabs
1. **Case input**: seven sample cases (two approve, four refer, one decline) (real financials + synthetic facility data), editable JSON.
2. **Score & drivers**: PD with uncertainty range, decision band, rules hit, reason codes by concept group, what-if on amount.
3. **Policy Q&A**: ask in English or Vietnamese. Answers quote the clause verbatim, abstain when unsupported, and warn on amended sources.
4. **Memo**: template, a deliberately error-prone mock LLM (to watch the verifier work), or Claude.
5. **Audit & overrides**: direction-constrained overrides and the hash-chained audit trail.
6. **Analyst**: ask "what if we cut Gamma's facility by half?" or "compare Alpha and Zeta". It uses read-only tool calls (Claude with a key, rule-based planner without), and the answer is verified like a memo.

## Repo map

| Path | What |
|---|---|
| `src/vcmc/data/` | loaders (checksummed), point-in-time features, feature catalogs, leakage screen |
| `src/vcmc/models/` | baselines, calibration, two-tier stacking, SHAP explanations, artifacts |
| `src/vcmc/simulator/` | SYNTHETIC world with known true PD |
| `src/vcmc/decision/` | cost-based bands, strict rules, hard stops, overrides |
| `src/vcmc/tools/` | deterministic tools: score, explain, debt group (Circular 31/2024), provisioning (Decree 86/2024) |
| `src/vcmc/rag/` | clause-level parser, BM25, English glossary, extractive answers with abstention |
| `src/vcmc/memo/` | fact ledger, schema, renderer, **verifier**, template, LLM writers, red-team operators |
| `src/vcmc/agent/` | analyst agent: read-only tools, step limit, verified final answer |
| `src/vcmc/audit/` | hash-chained audit log |
| `app/`, `src/vcmc/api/` | Streamlit UI, FastAPI |
| `eval/` | every evaluation script + frozen gold sets |
| `docs/` | model-risk documentation and weekly reports |

## Data and attribution
- **US listed-company bankruptcy data:** Lombardo et al. (2022), *Future Internet* 14(8):244, github.com/sowide/bankruptcy_dataset, CC BY 4.0.
- **Polish Companies Bankruptcy:** Tomczak (2016), UCI ML Repository, DOI 10.24432/C5F600, CC BY 4.0.

Neither dataset is redistributed; both are downloaded at run time. See [data/README.md](data/README.md).

The regulations are official texts from the Vietnamese Official Gazette (congbao.chinhphu.vn). The sample credit policy was written by this project.

## License
MIT (code). Data under its own licenses, above.
