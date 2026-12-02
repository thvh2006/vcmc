PY ?= .venv/bin/python

.PHONY: setup data lint test baselines oot explain sim models samples rag memo monitor sector agent tuning clean_check macro stress structured definitions abstain eval app api all check_key
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
data:                    ## download public data, verify SHA-256
	$(PY) -m vcmc.data.polish
	$(PY) -m vcmc.data.us
	$(PY) -m vcmc.data.macro
lint:
	$(PY) -m ruff check src tests eval app
baselines:               ## week 1: Polish baselines (not out-of-time)
	$(PY) -m eval.model_eval
oot:                     ## week 2: US out-of-time + calibration
	$(PY) -m eval.model_eval_us
explain:                 ## week 2: final Tier-1 artifact + SHAP
	$(PY) -m eval.explain_eval
sim:                     ## week 2: SYNTHETIC two-tier validation
	$(PY) -m eval.sim_eval
models:                  ## week 3: production bundle, bands, sensitivity (needed by app/API/tests)
	$(PY) -m eval.build_production
samples:
	$(PY) -m eval.make_sample_cases
rag:                     ## week 4
	$(PY) -m eval.rag_eval
structured:              ## v8: structured lookup for numeric policy questions (needs rag)
	$(PY) -m eval.rag_structured_eval
definitions:             ## v9: term lookup for definitional policy questions (needs rag)
	$(PY) -m eval.rag_definition_eval
abstain:                 ## v10: subject-support gate (decision experiment; not adopted)
	$(PY) -m eval.rag_abstain_eval
memo:                    ## week 5
	$(PY) -m eval.memo_eval
monitor:                 ## week 6
	$(PY) -m eval.monitoring_sim
sector:
	$(PY) -m eval.sector_eval
agent:
	$(PY) -m eval.agent_eval
macro:                   ## v6: macro features rolling backtest (decision experiment)
	$(PY) -m eval.macro_backtest
stress:                  ## v6: stress test on the latest portfolio
	$(PY) -m eval.stress_test
clean_check:             ## measurement: AUC on rows without accounting errors
	$(PY) -m eval.clean_subset_eval
tuning:                  ## v5: interval calibration + band re-tuning (SYNTHETIC)
	$(PY) -m eval.decision_tuning
eval: baselines oot explain sim models samples rag structured definitions abstain memo monitor sector agent tuning clean_check macro stress
test:
	$(PY) -m pytest
app:
	.venv/bin/streamlit run app/streamlit_app.py --server.headless true --browser.gatherUsageStats false
api:
	.venv/bin/uvicorn vcmc.api.main:app --port 8000
all: data lint eval test   ## reproduce everything from scratch
check_key:               ## says whether an Anthropic key is available (never prints it)
	@$(PY) -c "import os, vcmc.config; print('ANTHROPIC_API_KEY:', 'set' if os.environ.get('ANTHROPIC_API_KEY') else 'NOT set (add it to .env)')"
