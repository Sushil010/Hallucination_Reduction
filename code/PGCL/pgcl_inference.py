"""
Classifiers for domain and risk assessment of user queries.
Uses trained DistilBERT models to enable adaptive generation.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


TEMP_MAP = {"high": 0.2, "mid": 0.5, "low": 0.8}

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


class PGCLClassifier:
    """
    Loads and runs domain and risk classifiers (DistilBERT models).
    Adjusts generation temperature based on assessed risk level.
    """

    def __init__(self, domain_model_path: str, risk_model_path: str,
                 device: str = "cpu"):
        self.device = device

        self.domain_tok   = AutoTokenizer.from_pretrained(domain_model_path)
        self.domain_model = AutoModelForSequenceClassification.from_pretrained(
            domain_model_path).to(device)

        self.risk_tok   = AutoTokenizer.from_pretrained(risk_model_path)
        self.risk_model = AutoModelForSequenceClassification.from_pretrained(
            risk_model_path).to(device)

        self.domain_model.eval()
        self.risk_model.eval()

    def _predict(self, model, tokenizer, text: str) -> str:
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                        padding="max_length", max_length=128).to(self.device)
        with torch.no_grad():
            logits = model(**enc).logits
        idx = int(logits.argmax(-1).item())
        return model.config.id2label[idx]

    def classify(self, query: str) -> dict:
        """Returns {'domain': str, 'risk': str, 'temperature': float}"""
        domain = self._predict(self.domain_model, self.domain_tok, query)
        risk   = self._predict(self.risk_model,   self.risk_tok,   query)
        return {
            "domain": domain,
            "risk": risk,
            "temperature": TEMP_MAP.get(risk.lower(), 0.5),
        }

    def build_structured_prompt(self, query: str, domain: str, risk: str,
                                 evidence: str = "", verified_facts: str = "") -> str:
        """
        Create a prompt that provides context and enforces factual grounding.
        Includes domain awareness, risk level, and optional evidence/facts.
        """
        facts_block = f"\n[VERIFIED FACTS]\n{verified_facts}\n[END VERIFIED FACTS]\n" \
                      if verified_facts else ""
        evidence_block = f"\n[EVIDENCE]\n{evidence[:2000]}\n[END EVIDENCE]\n" \
                         if evidence else ""
        return (
            f"SYSTEM: You are a precise assistant. Domain: {domain}. Risk: {risk}.\n"
            f"Rules: cite evidence when provided; admit uncertainty instead of guessing; "
            f"avoid unverifiable claims; keep reasoning grounded in provided sources.\n"
            f"{facts_block}"
            f"{evidence_block}"
            f"\nUser query: {query}\nAnswer:"
        )

    def build_surgical_prompt(self, failed_sentence: str, evidence: str,
                               domain: str, risk: str) -> str:
        return SURGICAL_CORRECTION_PROMPT.format(
            domain=domain, risk=risk,
            evidence=evidence[:2000],
            failed_sentence=failed_sentence,
        )
