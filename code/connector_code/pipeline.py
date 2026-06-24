"""
Main pipeline orchestrator that combines domain/risk classification,
LLM generation, and fact verification to reduce hallucinations.
"""

import math
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from PGVL_rag.tree_rag_retriever import HybridTreeRetriever, load_tree

# Configuration paths - update these to point to your saved models
DOMAIN_MODEL_PATH = "models/pgcl-domain-model"
RISK_MODEL_PATH   = "models/pgcl-risk-model"
TREE_INDEX_PATH   = "models/tree_index.json"
GROQ_API_KEY      = "GROQ_API_KEY_HERE"

# Embedding model used for computing semantic consistency
SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"

# TruthScore thresholds and weights
ALPHA         = 0.6   # balance between verifier score and retrieval score
TAU_BASE      = 0.70  # minimum acceptance threshold
ENTROPY_SCALE = 0.15  # how much entropy influences the threshold


# PGCL: Pre-Generation Control Layer

class PGCLClassifier:
    """Classify user queries by domain and risk level using DistilBERT models."""

    def __init__(self, domain_path: str, risk_path: str):
        self.domain_tok   = AutoTokenizer.from_pretrained(domain_path)
        self.domain_model = AutoModelForSequenceClassification.from_pretrained(domain_path)
        self.risk_tok     = AutoTokenizer.from_pretrained(risk_path)
        self.risk_model   = AutoModelForSequenceClassification.from_pretrained(risk_path)
        self.domain_model.eval()
        self.risk_model.eval()

    def _predict(self, model, tokenizer, text: str) -> str:
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                        padding="max_length", max_length=128)
        with torch.no_grad():
            logits = model(**enc).logits
        idx = logits.argmax(-1).item()
        return model.config.id2label[idx]

    def classify(self, query: str) -> tuple[str, str]:
        domain = self._predict(self.domain_model, self.domain_tok, query)
        risk   = self._predict(self.risk_model,   self.risk_tok,   query)
        return domain, risk


def get_temperature(risk: str) -> float:
    """Map risk tier to LLM generation temperature (Section 5.4 of proposal)."""
    return {"high": 0.2, "mid": 0.5, "low": 0.8}.get(risk.lower(), 0.5)


def generate_with_entropy(query: str, temperature: float) -> tuple[str, float]:
    """
    Generate an answer and compute the average token entropy.
    Returns the generated text and entropy score for confidence estimation.
    """
    candidate = f"[PLACEHOLDER ANSWER for: '{query}' at temp={temperature}]"
    avg_entropy = 0.4  # placeholder — replace with real token-level entropy
    return candidate, avg_entropy


# PGVL: Post-Generation Verification - Entropy-weighted truth scoring

def dynamic_threshold(avg_entropy: float) -> float:
    """tau*(y) = tau_base + lambda * sigmoid(H_bar)"""
    sig = 1.0 / (1.0 + math.exp(-avg_entropy))
    return TAU_BASE + ENTROPY_SCALE * sig


def compute_R_y(candidate: str, evidence_chunks: list[str],
                sbert: SentenceTransformer) -> float:
    """Retrieval consistency score: mean cosine similarity of candidate vs evidence."""
    if not evidence_chunks:
        return 0.0
    cand_emb = sbert.encode([candidate])
    evid_emb = sbert.encode(evidence_chunks)
    sims = cosine_similarity(cand_emb, evid_emb)[0]
    return float(np.mean(sims))


def compute_truth_score(V_y: float, R_y: float) -> float:
    """TruthScore(y) = alpha * V(y) + (1 - alpha) * R(y)"""
    return ALPHA * V_y + (1 - ALPHA) * R_y


# Targeted rewrite of problematic statements based on evidence

SURGICAL_CORRECTION_PROMPT = """\
SYSTEM: You are a factual correction engine. Rewrite ONLY the target sentence.
Rules:
1. Rewrite ONLY [TARGET SENTENCE]. Do not alter anything else.
2. The rewrite MUST be grounded in [EVIDENCE]. Do not speculate.
3. If unverifiable, output: "I cannot verify this claim with available evidence."
4. Output a single corrected sentence. Nothing else.

Domain: {domain}
Risk Level: {risk}

[EVIDENCE]
{evidence}
[END EVIDENCE]

[TARGET SENTENCE]
{failed_sentence}
[END TARGET SENTENCE]

Corrected sentence:"""


def surgical_correction(candidate: str, evidence_text: str,
                        domain: str, risk: str,
                        temperature: float) -> str:
    """
    Ask the LLM to rewrite a specific failing statement using provided evidence.
    """
    prompt = SURGICAL_CORRECTION_PROMPT.format(
        domain=domain, risk=risk,
        evidence=evidence_text[:2000],  # cap to avoid token overflow
        failed_sentence=candidate,
    )
    # TODO: replace with your prompt-aware LLM call, e.g.:
    #   corrected, _ = your_llm.generate(prompt, temperature=temperature)
    corrected, _ = generate_with_entropy(prompt, temperature=temperature)
    return corrected


def run_pipeline(user_query: str, verbose: bool = True) -> dict:
    # Step 1: Classify query domain and risk level
    pgcl       = PGCLClassifier(DOMAIN_MODEL_PATH, RISK_MODEL_PATH)
    domain, risk = pgcl.classify(user_query)
    temperature  = get_temperature(risk)
    if verbose:
        print(f"[PGCL] Domain={domain} | Risk={risk} | Temp={temperature}")

    # Step 2: Generate initial answer with entropy tracking
    candidate, avg_entropy = generate_with_entropy(user_query, temperature)
    tau = dynamic_threshold(avg_entropy)
    if verbose:
        print(f"[LLM]  avg_entropy={avg_entropy:.4f} | tau*={tau:.4f}")

    # Step 3: Retrieve supporting evidence from indexed documents
    tree_root, chunk_store = load_tree(TREE_INDEX_PATH)
    from langchain_huggingface.embeddings import HuggingFaceEmbeddings
    from langchain_groq import ChatGroq
    embeddings = HuggingFaceEmbeddings(model_name=SBERT_MODEL)
    llm = ChatGroq(model_name="qwen/qwen3-32b", api_key=GROQ_API_KEY,
                   temperature=0, max_tokens=512)

    retriever_cfg = {
        "semantic_weight": 0.70, "keyword_weight": 0.30,
        "score_threshold": 0.40, "top_k_nodes": 3, "use_hyde": False,
    }
    retriever = HybridTreeRetriever(tree_root, chunk_store, embeddings,
                                    llm, retriever_cfg)
    results = retriever.retrieve(candidate)
    evidence_chunks = [c.page_content for r in results for c in r["chunks"]]
    evidence_text   = "\n\n".join(evidence_chunks)

    # Step 4: Compute truth score from verifier and retrieval consistency
    sbert = SentenceTransformer(SBERT_MODEL)
    V_y   = 0.8   # Placeholder: use LLM judge in production
    R_y   = compute_R_y(candidate, evidence_chunks, sbert)
    ts    = compute_truth_score(V_y, R_y)
    if verbose:
        print(f"[PGVL] V_y={V_y:.3f} | R_y={R_y:.3f} | TruthScore={ts:.3f} | tau*={tau:.4f}")

    # Step 5: Accept or correct based on truth score threshold
    if ts >= tau:
        final_output = candidate
        decision     = "ACCEPTED"
    else:
        if verbose:
            print("[PGVL] Score below threshold - rewriting with evidence")
        final_output = surgical_correction(candidate, evidence_text,
                                           domain, risk, temperature)
        decision = "CORRECTED"

    print(f"\n[RESULT] Decision={decision}\n{final_output}")
    return {
        "query": user_query, "domain": domain, "risk": risk,
        "temperature": temperature, "candidate": candidate,
        "avg_entropy": avg_entropy, "tau_dynamic": tau,
        "V_y": V_y, "R_y": R_y, "truth_score": ts,
        "decision": decision, "final_output": final_output,
    }


if __name__ == "__main__":
    result = run_pipeline("What is the recommended dosage of ibuprofen for adults?")
    print(json.dumps({k: v for k, v in result.items()
                      if k != "final_output"}, indent=2))
