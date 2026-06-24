# Data & Models Setup Guide

This repository contains code only. Large model files and datasets are excluded due to GitHub's file size limits. Follow the steps below to set up your environment.

## Directory Structure

```
model/
  ├── PGCL_domain/          # Domain classifier
  └── PGCL_risk/            # Risk classifier

dataset/
  ├── Benchmark_dataset/    # Evaluation benchmarks
  │   ├── HotpotQA/
  │   └── TruthfulQA/
  ├── Domain_classifier/    # Training data for domain classifier
  ├── Risk_classifier/      # Training data for risk classifier
  └── Tree_RAG_dataset/     # Source documents for retrieval
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Pretrained Models

The trained DistilBERT classifiers need to be placed in `model/` directory:

- **PGCL Domain Classifier** → `model/PGCL_domain/`
- **PGCL Risk Classifier** → `model/PGCL_risk/`

These contain:
- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`
- `vocab.txt`

**Getting models:**
- If you have access to the training setup, generate models from Jupyter notebooks
- Otherwise, contact the research team for pretrained model links

### 3. Prepare Benchmark Datasets

**HotpotQA:**
- Download from: https://hotpotqa.github.io/
- Place `.json` files in `dataset/Benchmark_dataset/HotpotQA/`

**TruthfulQA:**
- Download from: https://github.com/sylinrl/TruthfulQA
- Place `.csv` files in `dataset/Benchmark_dataset/TruthfulQA/`

### 4. Prepare Training Datasets

**Domain Classifier Training Data:**
- Medical, Legal, Scientific, Creative, Banking domain datasets
- Place `.csv` files in `dataset/Domain_classifier/`

**Risk Classifier Training Data:**
- Risk level annotations across different domains
- Place in `dataset/Risk_classifier/`

**Tree-RAG Source Documents:**
- PDF or text documents for the retrieval index
- Place in `dataset/Tree_RAG_dataset/`

### 5. Create Document Index (Optional)

If using custom documents, build the Tree-RAG index:

```bash
python code/PGVL_rag/build_index.py --documents dataset/Tree_RAG_dataset/ --output model/tree_index.json
```

### 6. Configure Pipeline

Edit `code/connector_code/pipeline.py` and set:

```python
DOMAIN_MODEL_PATH = "model/PGCL_domain"
RISK_MODEL_PATH   = "model/PGCL_risk"
TREE_INDEX_PATH   = "model/tree_index.json"
GROQ_API_KEY      = "your-api-key-here"
```

### 7. Run Pipeline

```bash
python code/connector_code/pipeline.py
```

## Notes

- All `.safetensors` files are model weights (250+ MB each)
- Large `.json` and `.csv` files (50-500 MB) are dataset files
- These are excluded from this repository to keep it lightweight
- Keep local copies on your machine for development

## Questions?

Contact the research team or refer to individual module docstrings for more details.
