# Portfolio blurbs

**One line (CV):** Built a "verifiable" corporate credit memo copilot. A real-data PD model (out-of-time AUC 0.89), SHAP reason codes, cost-based decision bands and RAG over Vietnamese banking regulations (TT 31/2024, NĐ 86/2024) feed a fact ledger. An LLM writes the memo with placeholders only, and a deterministic verifier (12 checks; 100% detection on 322 red-team memos, 0 false rejects on 147 clean ones) blocks any untraceable number or citation.

**LinkedIn / README pitch (3 lines):**
- LLMs make up numbers. Here, every number in a credit memo comes from a deterministic tool, and the LLM can only point to it.
- Tier-1 financial PD trained and tested out-of-time on 78k US firm-years; two-tier stacking validated in a simulator with known true PD; decision bands from break-even economics instead of copied cut-offs.
- Model-risk documentation (model card, validation report, monitoring plan) with honest findings: a company-level label bug in the public dataset, 40% of rows failing accounting identities, and a drift test where score PSI alone missed a shock.

**Pinned-repo description:** Credit scoring + policy RAG + LLM memo writer where a verifier blocks every number that does not come from a tool. Real data where possible, SYNTHETIC labelled everywhere else.
