# Project status — 30 Nov 2026

Verifiable Credit Memo Copilot, measured against `PLAN.md` v2 (6 weeks, MoSCoW). Commit `7211c58` plus this file. **171 tests pass.**

**Bottom line:**
- Every **Must** and **Should** item is built, and the **Could** items are built except embedding retrieval, true out-of-time testing of Tier 2, and deployment.
- The demo product works locally in no-key mode.
- **Not ready for a client demo** until items 1–3 under "What you need to do next" are done.

---

## 1. Done

| Plan week / item | Status | Evidence |
|---|---|---|
| **W1** repo, CI, data loaders, checksums, go/no-go gate | ✅ | [week1_gate.md](docs/week1_gate.md) |
| **W2** Tier-1 financial PD, real data, **true out-of-time** | ✅ AUC **0.872** [0.836, 0.904] vs LR 0.789 | [week2_tier1_oot.md](docs/week2_tier1_oot.md), [model_card.md](docs/model_card.md) |
| W2 calibration comparison (Platt, isotonic, prior-shift, scaled-PD) | ✅ Platt, slope 0.97 | same |
| W2 SHAP reason codes (by concept group, stability-tested) | ✅ | same §6 |
| W2 simulator + Tier-1 non-financial + Tier-2 stacking (SYNTHETIC) | ✅ AUC 0.856 vs oracle 0.890 | [simulator.md](docs/simulator.md) |
| **W3** cost-based bands, PD interval rule, strict rules, hard stops, override matrix, audit log | ✅ | [week3_decision.md](docs/week3_decision.md) |
| W3 tools: debt group (Circular 31/2024 Art. 10), provisioning (Decree 86/2024 Art. 4, 6, 7) | ✅ clause-level citations | same §4 |
| **W4** policy RAG: clause parser, BM25 (with and without diacritics), abstention, gold set | ✅ English Recall@3 0.86; 100% abstention on off-topic and injection | [validation_report §2.4](docs/validation_report.md) |
| W4 English questions over Vietnamese law (glossary) | ✅ (added after the "all English" request) | same |
| **W5** fact ledger, placeholder memos, 11-check verifier, retry + template fallback | ✅ 276 corrupted memos, 100% caught; 0/126 false rejects | [validation_report §2.5](docs/validation_report.md) |
| W5 mock LLMs + real-Claude writer + smoke-test script | ✅ code done (real run pending) | `src/vcmc/memo/llm.py`, `eval/real_llm_smoke.py` |
| **W6** Streamlit app (6 tabs), FastAPI, Makefile `make all`, CI workflow | ✅ app checked in browser | [README.md](README.md) |
| W6 docs: architecture, model card, validation report, monitoring plan, limitations, deploy, portfolio blurbs | ✅ | `docs/` |
| W6 monitoring simulation (PSI + injected drift) | ✅ | [monitoring_plan.md](docs/monitoring_plan.md) |
| Could: analyst agent (read-only tools, verified answers) | ✅ harness tested; real-LLM run pending | [architecture.md](docs/architecture.md) |
| Could: FastAPI, drift simulation | ✅ | — |
| Follow-up: sector breakdown | ✅ Mining under-predicted ~3× | [validation_report §2.1](docs/validation_report.md) |
| Follow-up: data repair experiment (v3) | ✅ run, **not adopted** (val AUC −0.030) | [v3_repair_experiment.md](docs/v3_repair_experiment.md) |
| Everything in English | ✅ except the two official Vietnamese legal texts, quoted as "original Vietnamese" | — |
| Git repository + first commit | ✅ local only | `git log` |

### Findings worth knowing (all documented)
- **US dataset label bug:** the source label is company-level, not one-year-ahead. A correct one-year label was derived.
- **Data errors:** 40% of US rows have thousands-separator errors. Repair works, but the tree model scores *lower* on clean data, so the reported AUC may be somewhat optimistic.
- **Polish data:** the plan named the wrong file for the 1-year horizon (`5year.arff`, not `1year.arff`), and the dataset cannot support out-of-time testing.
- **Stacking leakage** shows up in calibration (slope 0.79), not in AUC.
- **Monitoring:** score PSI alone missed an injected leverage shock, so feature-PSI and mean-PD triggers were added.
- **Sectors:** ranking holds across them; calibration does not (Mining 5.0% observed vs 1.6% predicted).

---

## 2. Not done

| Item | Why | Blocks |
|---|---|---|
| Circular 37/2025 (amends Circular 31/2024) not in the corpus | official files could not be downloaded by script | **any client demo** |
| No real-LLM results (memo writer, analyst agent) | needs your API key and spend | claims about LLM behaviour |
| Not pushed to GitHub | `gh` not installed; publishing is your call | portfolio link |
| Docker image never built | Docker not installed on this machine | hosted demo |
| Not deployed (Streamlit Cloud / HF Spaces) | needs your account | public demo link |
| Sector calibration not applied | found after the model was frozen | real use |
| Embedding / hybrid retrieval | plan "Could", not started | better RAG recall |
| True out-of-time testing of Tier 2 | no real facility data exists | — (plan "Won't" for real data) |
| XGBoost | `libomp` missing; sklearn GBM used instead | none (same role) |
| Auth, multi-user, production hardening | plan "Won't" | — |

### Known weak spots in what *is* built
- **RAG:** 19% of answerable English questions abstain. Numeric questions are weakest (58% citation-correct). Provision-rate questions sometimes hit the microfinance clause.
- **Verifier gap:** it does not check that a valid citation *supports* its claim (0% detection, documented).
- **Uncertainty interval:** the 80% PD interval covers the true PD only 44% of the time (estimation noise only).
- **Workload:** the conservative scenario refers about 62% of synthetic cases to humans.
- **Self-graded evaluation:** red-team operators and gold questions were written by the same author.

---

## 3. What you need to do next (in this order)

1. **Read Circular 37/2025.** Update `data/policy/` and `src/vcmc/tools/debt_classification.py` if any rule changed; the tests show where. *Blocks client demos.*
2. **Run the real-LLM checks** with your key (small cost):
   ```bash
   export ANTHROPIC_API_KEY=...
   .venv/bin/python -m eval.real_llm_smoke --n 20
   .venv/bin/python -m eval.agent_eval --llm
   ```
   Then add the numbers to `docs/validation_report.md` and commit `eval/results_real_llm.json`.
3. **Publish the repo.** Create an empty repo on github.com (private first), then:
   ```bash
   git remote add origin https://github.com/<you>/vcmc.git
   git push -u origin main
   ```
4. **Hosted demo.** Install Docker and run `docker build -t vcmc .`, or use HF Spaces with Docker. See [deploy.md](docs/deploy.md).
5. **Optional improvements**, roughly by value:
   - sector calibration;
   - clean-source data and retrain;
   - embedding retrieval for numeric RAG questions;
   - a citation-relevance check in the verifier.

## How to run
```bash
cd vcmc
make setup   # only if .venv is missing
make app     # http://localhost:8501
make all     # reproduce everything (~15 min)
```
