# Deploy and run

## Local (one command after setup)

```bash
make setup     # venv + pinned deps (Python 3.9+; CI tests both 3.9 and 3.11; Streamlit Cloud runs 3.11)
make all       # download data (SHA-256 checked), run every evaluation, build models, run tests (~15 min)
make app       # Streamlit on http://localhost:8501
make api       # FastAPI on http://localhost:8000/docs
```

## Docker

```bash
docker build -t vcmc .
docker run -p 8501:8501 vcmc                                   # no-key template mode
docker run -p 8501:8501 -e ANTHROPIC_API_KEY=sk-ant-... vcmc   # LLM mode
```

The image downloads the public datasets and builds every artifact at build time, so data is never committed.

## Streamlit Community Cloud / Hugging Face Spaces

1. Push the repo to GitHub. **`.env`, `data/raw/` and `artifacts/` are git-ignored; keep them that way.**
2. Artifacts must exist at start-up. Either:
   - **(a)** use the Docker image (HF Spaces supports Docker), or
   - **(b)** add a start-up step that runs `make PY=python data models samples rag`. That takes 3–5 minutes on first boot.
3. App entry point: `app/streamlit_app.py`. Put `ANTHROPIC_API_KEY` in the platform's **secrets** store, never in the repo.

## Turning on LLM mode
- Set `ANTHROPIC_API_KEY` (or `ant auth login`). The app then shows a third writer, "Claude (claude-opus-5-5)".
- The model writes structured JSON with placeholders only. Server-side refusal fallback is enabled (`fallbacks="default"`). Every output still goes through the verifier: up to 2 retries with findings, then the deterministic template.

## Real-LLM smoke test (you run it; it costs money)

```bash
python -m eval.real_llm_smoke --n 20
```

It writes `eval/results_real_llm.json`: first-pass verifier rate, mean attempts, fallback rate, failed checks, model and timestamp. Commit it with the date, and record the results in the validation report.

Checklist:
- [ ] key set, `make models samples` done
- [ ] 20 runs complete, no exceptions
- [ ] fallback rate noted; if > 25%, look at `checks_failed_across_attempts` first
- [ ] open 2 memos in the app and read them as a credit officer would
