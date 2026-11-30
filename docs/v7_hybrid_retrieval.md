# v7: hybrid retrieval (BM25 + multilingual embeddings)

Date: 2026-11-30 · Code: `src/vcmc/rag/embed.py`, `eval/rag_hybrid_eval.py` · Numbers: `reports/rag_hybrid.json`

## Problem

Policy Q&A uses BM25 plus a hand-written English→Vietnamese glossary. On the English test split:

| Metric | Value |
|---|---|
| Recall@3 | 0.86 |
| Answered | 81% |
| Citation accuracy when answered | 87% |
| End-to-end correct | 70% |
| Numeric questions, citation correct | 58% |
| Definitional questions, citation correct | 62% |

English words outside the glossary cannot match the Vietnamese text.

## Method

- **Embedding model:** `intfloat/multilingual-e5-small` (MIT licence, about 100 languages including Vietnamese), run locally with ONNX Runtime. No API calls.
  - Chunks are embedded once as `passage: …` and questions as `query: …` (the model's convention).
  - Mean pooling, L2-normalised; cosine similarity.
- **Hybrid ranking:** reciprocal-rank fusion of the existing candidate list (BM25 + glossary + re-ranking) and the embedding ranking:

  score = 1/(60 + rank_BM25) + w · 1/(60 + rank_embed)

- **Abstention:** unchanged. The same coverage rule and per-language thresholds are applied to the new top hit, so off-topic and injection questions are still gated by word overlap with the cited clause, not by embedding similarity.

## Protocol (fixed before any result)

- **Tuning:** only w ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2} is tuned, on the **English dev split** (every third question). The objective is end-to-end correct (answered with the gold clause and a verbatim quote); ties go to the smaller w.
- **Adoption rule:** adopt the hybrid only if, on dev:
  1. end-to-end correct improves by ≥ 0.05 (about one more question in 20);
  2. abstention on unanswerable questions stays at 100%;
  3. Recall@3 does not fall.
- **Test:** the English test split is then scored **once** for the chosen setting. The Vietnamese-question split is reported without re-tuning.
- **Deployment:** if adopted, the model (about 470 MB) must also run on Streamlit Cloud; memory and start-up time are checked before switching the live app.

## Results (`reports/rag_hybrid.json`): **not adopted**

**Dev split (18 answerable + 3 unanswerable English questions), by fusion weight w:**

| w | Recall@1 | Recall@3 | Answered | Citation accuracy | End-to-end correct | Abstain (unanswerable) |
|---|---|---|---|---|---|---|
| **0 (BM25 only)** | **0.78** | **0.94** | 94% | 76% | **0.72** | 100% |
| 0.25 | 0.72 | 0.83 | 83% | 80% | 0.67 | 100% |
| 0.5 | 0.67 | 0.78 | 83% | 73% | 0.61 | 100% |
| 1.0 | 0.61 | 0.67 | 78% | 71% | 0.56 | 100% |
| 2.0 | 0.39 | 0.67 | 72% | 46% | 0.33 | 100% |

- Every non-zero weight is worse, and steadily so as the weight grows. The best setting is w = 0, so the rule picks "no change".
- The test split was scored only for the unchanged setting: identical to week 4 (end-to-end 0.70, citation accuracy 87%, abstention 100%).
- Abstention stayed at 100% at every weight, as designed: the coverage gate, not the embedding, decides whether to answer.

**Why (diagnostic on all answerable questions, post-hoc; no decision taken from it):**

| Retrieval alone | Recall@1 | Recall@3 | Recall@10 |
|---|---|---|---|
| Embeddings, English question | 0.22 | 0.38 | 0.64 |
| Embeddings, glossary-translated Vietnamese question | 0.55 | 0.75 | 0.91 |
| BM25 alone (both languages) | 0.53 | 0.82 | 0.96 |

- The implementation was checked: unit-norm vectors, no NaNs, no chunk truncated (median 101 tokens, max 425 of 512).
- **The small multilingual model does not bridge English questions to Vietnamese legal text well.** Recall@3 is 0.38, against 0.82 for BM25 with the hand-written glossary.
  - Legal clauses differ mostly in exact terms (day ranges, debt groups, provisioning rates). Lexical matching captures those terms better than a 118M-parameter general-purpose embedding.
- Example: for "Which debt group is a loan 91–180 days past due classified in?", the embedding's top three are a sample-policy clause and two *neighbouring* clauses of Art. 10 (groups 2 and 4), not the group-3 clause. Neighbouring clauses look almost the same to the model.

## Conclusions

1. **Hybrid retrieval with `multilingual-e5-small` is not adopted.** Production stays on BM25 + glossary + re-ranking (`embeddings.hybrid_weight: 0`).
2. The code remains (`src/vcmc/rag/embed.py`, `PolicyQA(dense=…, hybrid_weight=…)`) so a stronger model can be tried with one config change. Candidates are `bge-m3` or `multilingual-e5-large`, both about 2.2 GB. They are too heavy for the free Streamlit Cloud tier, so that would be a local or paid-hosting experiment.
3. The weak spots remain: numeric questions (58% citation-correct) and definitional ones (62%). The most promising next step is **not** embeddings but **structure-aware lookup**: parse the day ranges, rates and group numbers in Art. 10 and Decree 86 into a table, and answer numeric questions from it. That is the same idea as the deterministic debt-group tool already used for memos.

## Reproduce

```bash
.venv/bin/pip install "onnxruntime==1.19.2" "tokenizers>=0.19,<0.22"   # optional extras, not in requirements.txt
.venv/bin/python -m vcmc.rag.embed            # downloads + verifies about 490 MB (MIT licence)
.venv/bin/python -m eval.rag_hybrid_eval
```
