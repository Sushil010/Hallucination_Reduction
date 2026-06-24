# Dual Layer approach for LLM Hallucination Reduction

**Khowpa College of Engineering — R&D Unit**  
*Research Team: Anish Baral (PI), Sushil Sharma, Bijay Kadariya*

---

## Overview

This project reduces hallucinations in Large Language Model responses by combining two complementary approaches:

1. **Pre-Generation Control (PGCL)** — Classifies incoming queries by domain and risk level, then adapts the generation temperature to encourage appropriate confidence levels
2. **Post-Generation Verification (PGVL)** — Scores answers using evidence retrieval and entropy metrics, rewriting problematic claims rather than regenerating entire responses

The system is designed to work with any LLM backend and learns from domain-specific document indexes to ground answers in verifiable facts.

## How It Works

```
User Query
    ↓
Domain & Risk Classification  [PGCL Layer]
    ↓
Adaptive LLM Generation  [with confidence scoring]
    ↓
Evidence Retrieval & Scoring  [PGVL Layer]
    ↓
Accept or Rewrite Decision
    ↓
Final Output
```

### Key Components

- **Domain Classifier** — Identifies query domain (medical, legal, technical, etc.)
- **Risk Classifier** — Assesses response risk level (high-risk queries get lower temperature)
- **Tree-RAG Retriever** — Hybrid semantic + keyword search across indexed documents
- **TruthScore** — Combined metric from evidence consistency and entropy
- **Surgical Correction** — Targeted rewriting of problematic statements instead of full regeneration

## Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Configure paths
# Edit code/connector_code/pipeline.py:
#   - DOMAIN_MODEL_PATH: path to domain classifier
#   - RISK_MODEL_PATH: path to risk classifier  
#   - TREE_INDEX_PATH: path to document index
#   - GROQ_API_KEY: LLM backend API key

# Run pipeline
python code/connector_code/pipeline.py
```

## Project Structure

- `code/` — Main implementation
  - `connector_code/pipeline.py` — Orchestration logic
  - `PGCL/pgcl_inference.py` — Domain and risk classification
  - `PGVL_rag/tree_rag_retriever.py` — Evidence retrieval
- `dataset/` — Training and evaluation data
  - `Benchmark_dataset/` — HotpotQA and TruthfulQA
  - `Domain_classifier/` — Domain-specific training data
  - `Risk_classifier/` — Risk assessment training data
- `model/` — Pretrained classifiers
  - `PGCL_domain/` — Domain DistilBERT model
  - `PGCL_risk/` — Risk DistilBERT model

## Key Technical Insights

- Entropy-weighted thresholds allow the system to be stricter with low-confidence outputs
- Surgical rewriting (fixing specific claims) is faster than regeneration while maintaining coherence
- Hybrid retrieval combining semantic similarity + keyword matching improves evidence recall
- Risk-aware temperature scaling encourages conservative outputs for high-risk domains

## Benchmarks

| Approach | Accuracy | Improvement |
|----------|----------|-------------|
| Baseline LLM | — | — |
| PGCL only | — | — |
| PGVL only | — | — |
| **PGCL + PGVL** | — | — |

*Evaluation pending on full benchmark suite*
