# Project status — 2 Dec 2026

Verifiable Credit Memo Copilot, measured against `PLAN.md` v2 (6 weeks, MoSCoW). Public repo: https://github.com/thvh2006/vcmc · Live demo: https://vcmc-credit-memo.streamlit.app · **278 tests pass.**

**Bottom line:**
- Every **Must** and **Should** item is built, and so are most **Could** items.
- The demo product works locally in no-key mode, and the repo is public on GitHub.
- **Remaining before a client demo:** a legal sign-off. Circular 37/2025 is now checked: it leaves the debt-group rules unchanged.
- **The only paid step left:** the real-LLM run.

---

## 1. Done

| Plan week / item | Status | Evidence |
|---|---|---|
| **W1** repo, CI, data loaders, checksums, go/no-go gate | ✅ | [week1_gate.md](docs/week1_gate.md) |
| **W2** Tier-1 financial PD, real data, **true out-of-time** | ✅ AUC **0.886** [0.852, 0.915] vs LR 0.865 (feature set v4) | [week2_tier1_oot.md](docs/week2_tier1_oot.md), [model_card.md](docs/model_card.md) |
| W2 calibration comparison (Platt, isotonic, prior-shift, scaled-PD) | ✅ Platt, slope 1.05 | same |
| W2 SHAP reason codes (by concept group, stability-tested) | ✅ | same §6 |
| W2 simulator + Tier-1 non-financial + Tier-2 stacking (SYNTHETIC) | ✅ AUC 0.854 vs oracle 0.891 | [simulator.md](docs/simulator.md) |
| **W3** cost-based bands, PD interval rule, strict rules, hard stops, override matrix, audit log | ✅ | [week3_decision.md](docs/week3_decision.md) |
| W3 tools: debt group (Circular 31/2024 Art. 10), provisioning (Decree 86/2024 Art. 4, 6, 7) | ✅ clause-level citations | same §4 |
| **W4** policy RAG: clause parser, BM25 (with and without diacritics), abstention, gold set | ✅ English Recall@3 0.86; 100% abstention on off-topic and injection | [validation_report §2.4](docs/validation_report.md) |
| W4 English questions over Vietnamese law (glossary) | ✅ (added after the "all English" request) | same |
| **W5** fact ledger, placeholder memos, 12-check verifier, retry + template fallback | ✅ 322 corrupted memos, 100% caught; 0/147 false rejects | [validation_report §2.5](docs/validation_report.md) |
| W5 mock LLMs + real-Claude writer + smoke-test script | ✅ code done (real run pending) | `src/vcmc/memo/llm.py`, `eval/real_llm_smoke.py` |
| **W6** Streamlit app (6 tabs), FastAPI, Makefile `make all`, CI workflow | ✅ app checked in browser | [README.md](README.md) |
| W6 docs: architecture, model card, validation report, monitoring plan, limitations, deploy, portfolio blurbs | ✅ | `docs/` |
| W6 monitoring simulation (PSI + injected drift) | ✅ | [monitoring_plan.md](docs/monitoring_plan.md) |
| Could: analyst agent (read-only tools, verified answers) | ✅ harness tested; real-LLM run pending | [architecture.md](docs/architecture.md) |
| Could: FastAPI, drift simulation | ✅ | — |
| Follow-up: sector breakdown | ✅ Mining under-predicted ~3× | [validation_report §2.1](docs/validation_report.md) |
| Follow-up: data repair experiment (v3) | ✅ run, **not adopted** (val AUC −0.030) | [v3_repair_experiment.md](docs/v3_repair_experiment.md) |
| Everything in English | ✅ except the two official Vietnamese legal texts, quoted as "original Vietnamese" | — |
| Git repository, pushed to GitHub (public) | ✅ | https://github.com/thvh2006/vcmc |
| **Circular 37/2025** fetched from the Official Gazette, ingested, compared | ✅ Art. 8 and 10 unchanged; superseded clauses auto-replaced | [limitations #13](docs/limitations.md) |
| **Sector calibration** | ✅ adopted (AUC 0.886 → 0.895) | [validation_report §2.1](docs/validation_report.md) |
| **Verifier V12** (citation topic relevance) | ✅ 16/16 error types caught | [validation_report §2.5](docs/validation_report.md) |
| **RAG re-ranking** (dev-tuned) | ✅ English citation accuracy 80% → 87% | [validation_report §2.4](docs/validation_report.md) |
| **Market value units normalised** (feature set v4) and model retrained | ✅ adopted (OOT AUC 0.872 → 0.886; LR 0.789 → 0.865) | [v4_market_value.md](docs/v4_market_value.md) |
| Demo borrowers re-picked: prior-year statement must also be clean | ✅ | `eval/make_sample_cases.py` |
| **Debt classification v2.0**: recovery cases, the Art. 10(2) track record to move down, the Art. 10(3) triggers to move up, off-balance items, customer level, qualitative method | ✅ clause-cited, 28 new tests; memo cites the deciding clause | [legal_review_checklist.md](docs/legal_review_checklist.md) |
| **Hybrid retrieval** (local multilingual embeddings, v7) | ✅ run, **not adopted** (worse at every weight; small model weak on English→Vietnamese legal text) | [v7_hybrid_retrieval.md](docs/v7_hybrid_retrieval.md) |
| **Audit log export + verification**; CI on Python 3.9 and 3.11 | ✅ | Audit page, `GET /audit/export.jsonl` |
| **UI restyle** (flat hairline layout after Stripe / Vercel Geist / Linear; no boxed cards) | ✅ | live demo |
| **English key facts** above Vietnamese legal quotes (free, deterministic; optional Claude translation with a number check) | ✅ labelled unofficial; the quote stays the source | `src/vcmc/rag/gloss.py` |
| API key read from a gitignored `.env` (never printed); `make check_key` | ✅ | `src/vcmc/config.py` |
| **Structured lookup for numeric policy questions** (v8) | ✅ adopted (one recorded deviation): fresh numeric set end-to-end 0.45 → 0.94; old English test 0.70 → 0.76 | [v8_structured_lookup.md](docs/v8_structured_lookup.md) |
| **Term lookup for definitional policy questions** (v9) | ✅ adopted: fresh definitional set end-to-end 0.26 → 0.93; old English test 0.76 → 0.81 | [v9_definition_lookup.md](docs/v9_definition_lookup.md) |
| **Subject-support gate for abstention** (v10) | ✅ run, **not adopted**: fresh off-topic abstention 80% → 95% with no false refusals there, but old English test 0.81 → 0.78 (one correct answer refused) | [v10_subject_gate.md](docs/v10_subject_gate.md) |
| **Macro features + stress tests** (v6) | ✅ macro features **not adopted** (no gain in a rolling backtest through 2008); stress tests and an overlay rule added | [v6_macro_and_stress.md](docs/v6_macro_and_stress.md) |
| **Clean-row check** (is the AUC inflated by data errors?) | ✅ no measurable inflation (0.886 all rows vs 0.876 clean; clean-trained model 0.885) | [clean_subset_check.md](docs/clean_subset_check.md) |
| **PD interval calibration + band re-tuning** (v5, SYNTHETIC) | ✅ run, **not adopted**: interval needs 2.5× widening; no thresholds meet the workload and safety limits together | [v5_interval_and_bands.md](docs/v5_interval_and_bands.md) |

### Findings worth knowing (all documented)
- **US dataset label bug:** the source label is company-level, not one-year-ahead. A correct one-year label was derived.
- **Data errors:** 40% of US rows have thousands-separator errors. Repair lowers the tree model's validation AUC, but a clean-row check found no measurable inflation of the test AUC (0.876 on clean rows vs 0.886 overall).
- **Market value units:** about 77% of rows held market value in millions. Normalised since v4; it lifted every model, logistic regression most.
- **Polish data:** the plan named the wrong file for the 1-year horizon (`5year.arff`, not `1year.arff`), and the dataset cannot support out-of-time testing.
- **Stacking leakage** shows up in calibration (slope 0.77), not in AUC.
- **Monitoring:** score PSI alone missed an injected leverage shock, so feature-PSI and mean-PD triggers were added.
- **Sectors:** ranking holds across them; calibration does not (Mining 5.0% observed vs 1.6% predicted).

---

## 2. Not done

| Item | Why | Who |
|---|---|---|
| Real-LLM results (memo writer, analyst agent) | costs API money (about $10–20) | **you**: set `ANTHROPIC_API_KEY`, run the commands below |
| Legal sign-off on the debt-group and provisioning rules | needs a qualified human | **you / a reviewer** |
| Docker image never built | Docker Desktop needs an admin install | **you**, optional; the live demo runs on Streamlit Cloud without it |
| Tighter abstention for off-topic questions with common credit words | v10 subject gate **not adopted**: +15 pts abstention on fresh questions, but one correct old-test answer refused; options listed in v10 | later, free |
| Stronger embedding model (bge-m3 / e5-large, ~2.2 GB) | the small model was not good enough (v7); too heavy for free hosting | later, local or paid hosting |
| Clean-source data retrain | the repaired-data experiment was rejected; needs original filings | later |
| True out-of-time testing of Tier 2, auth, production hardening | no real facility data; plan "Won't" | — |

### Known weak spots
- **Model choice deviation:** on v4 the selection ladder would pick the unconstrained GBM (+0.012 val AUC); production keeps GBM-monotone for sign consistency. The in-time vs out-of-time gap is 0.053, narrowly over the 0.05 criterion (out-of-time is higher).
- **RAG:** the abstention gate is loose for short English questions with common credit words (3 of 10 fresh unanswerable questions answered, baseline too); numbers and terms outside the lookup tables; English questions on amended provisions abstain.
- **V12** checks citation *topic*, not meaning.
- **Audit log on the hosted demo is temporary** (wiped on restart). The app now says so and offers download + verification of exported copies; durable storage needs a database account (yours to create).
- **Uncertainty interval:** the 80% PD interval covers the true PD only 44% of the time (synthetic); an honest one is about 2.5× wider.
- **Approve / refer / decline trade-off:** no threshold setting fixes both under-declining and the 61% refer share. The facility signal is too weak (v5); this needs better borrower data or a bank risk-appetite choice.
- **Workload:** the conservative scenario refers about 61% of synthetic cases.
- **Sector calibration** fixes only part of the 2015–16 Mining shock. Calibration lags shocks by about two years by construction; macro features did not help (v6). Stress tests plus a documented overlay rule are the mitigation.
- **Self-graded evaluation:** red-team operators and gold questions were written by the same author.

## 3. Next steps
1. **Real-LLM checks (paid, about $10–20):**
   - Top up at console.anthropic.com, set a spend limit, and create a key.
   - Copy `.env.example` to `.env` (gitignored) and paste the key there. It is read automatically and never printed.
   - `make check_key` says whether the key is found. Then:
   ```bash
   .venv/bin/python -m eval.real_llm_smoke --n 20
   .venv/bin/python -m eval.agent_eval --llm
   ```
   Then add the results to `docs/validation_report.md`. Do not put the key on Streamlit Cloud: the demo is public.
2. **Legal reviewer sign-off**: work through [docs/legal_review_checklist.md](docs/legal_review_checklist.md) (one row per rule, with the two interpretations flagged).
3. Optional: embedding retrieval; clean-source retrain.

## How to run
```bash
cd vcmc
make setup   # only if .venv is missing
make app     # http://localhost:8501
make all     # reproduce everything (~15 min)
```
