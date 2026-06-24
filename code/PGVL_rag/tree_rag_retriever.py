"""
Hierarchical document retriever using semantic embeddings and keyword matching.
Builds and persists a tree index for efficient multi-level fact retrieval.
"""

import json
import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


# Data structures for hierarchical document representation

@dataclass
class TreeNode:
    node_id:     str                   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    level:       int                   = 0
    summary:     str                   = ""
    index_terms: List[str]             = field(default_factory=list)
    embedding:   Optional[List[float]] = None
    chunk_ids:   List[str]             = field(default_factory=list)
    page_range:  List[int]             = field(default_factory=list)
    children:    List["TreeNode"]      = field(default_factory=list)
    metadata:    Dict[str, Any]        = field(default_factory=dict)

    def is_leaf(self) -> bool:
        return len(self.children) == 0


# Serialization helpers for persisting the document tree

def _node_to_dict(node: TreeNode) -> dict:
    return {
        "node_id": node.node_id, "level": node.level,
        "summary": node.summary, "index_terms": node.index_terms,
        "embedding": node.embedding, "chunk_ids": node.chunk_ids,
        "page_range": node.page_range, "metadata": node.metadata,
        "children": [_node_to_dict(c) for c in node.children],
    }


def _dict_to_node(d: dict) -> TreeNode:
    children = [_dict_to_node(c) for c in d.pop("children", [])]
    node = TreeNode(**d)
    node.children = children
    return node


def save_tree(root: TreeNode, chunk_store: Dict[str, Document],
              path: str = "models/tree_index.json") -> None:
    payload = {
        "tree": _node_to_dict(root),
        "chunks": [
            {"chunk_id": c.metadata["chunk_id"],
             "text": c.page_content,
             "metadata": c.metadata}
            for c in chunk_store.values()
        ],
    }
    with open(path, "w") as f:
        json.dump(payload, f)
    print(f"Tree saved → {path}")


def load_tree(path: str = "models/tree_index.json"):
    """Returns (root: TreeNode, chunk_store: Dict[str, Document])"""
    with open(path) as f:
        payload = json.load(f)
    root = _dict_to_node(payload["tree"])
    store = {
        c["chunk_id"]: Document(page_content=c["text"], metadata=c["metadata"])
        for c in payload["chunks"]
    }
    print(f"Tree loaded ← {path}")
    return root, store


class HybridTreeRetriever:
    """
    Combines semantic similarity and keyword matching for document retrieval.
    Optionally uses hypothetical answers to improve vague query understanding.
    """

    DEFAULT_CONFIG = {
        "semantic_weight": 0.70,
        "keyword_weight":  0.30,
        "score_threshold": 0.40,
        "top_k_nodes":     3,
        "use_hyde":        False,   # set True for vague queries
    }

    def __init__(self, root: TreeNode, chunk_store: Dict[str, Document],
                 embeddings, llm, config: dict = None):
        self.root        = root
        self.chunk_store = chunk_store
        self.embeddings  = embeddings
        self.llm         = llm
        self.config      = {**self.DEFAULT_CONFIG, **(config or {})}
        self.nodes       = root.children

        self.bm25 = BM25Okapi([node.index_terms for node in self.nodes])
        self.node_emb_matrix = np.array(
            [node.embedding for node in self.nodes], dtype=np.float32
        )

        self.hyde_chain = PromptTemplate(
            template=(
                "Write a short paragraph (3-5 sentences) that would directly\n"
                "answer the following question. Be specific and use realistic\n"
                "terminology. Hypothesize a plausible answer — do not say\n"
                "you do not know.\n\nQuestion: {query}\n\nHypothetical answer:"
            ),
            input_variables=["query"],
        ) | llm

    def _embed_query(self, query: str) -> np.ndarray:
        if self.config.get("use_hyde"):
            resp = self.hyde_chain.invoke({"query": query})
            hypo = resp.content
            if "</think>" in hypo:
                hypo = hypo.split("</think>")[-1].strip()
            embed_text = hypo
        else:
            embed_text = query
        vec = self.embeddings.embed_query(embed_text)
        return np.array(vec, dtype=np.float32).reshape(1, -1)

    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        top_k  = top_k or self.config["top_k_nodes"]
        sw, kw = self.config["semantic_weight"], self.config["keyword_weight"]
        thresh = self.config["score_threshold"]

        query_vec = self._embed_query(query)
        cos       = cosine_similarity(query_vec, self.node_emb_matrix)[0]
        tokens    = query.lower().split()
        bm25_raw  = np.array(self.bm25.get_scores(tokens), dtype=np.float32)
        bm25_norm = bm25_raw / bm25_raw.max() if bm25_raw.max() > 0 else bm25_raw
        combined  = sw * cos + kw * bm25_norm
        ranked    = np.argsort(combined)[::-1]

        results = []
        for idx in ranked:
            score = float(combined[idx])
            if score < thresh or len(results) >= top_k:
                break
            node  = self.nodes[idx]
            cks   = [self.chunk_store[cid] for cid in node.chunk_ids
                     if cid in self.chunk_store]
            results.append({
                "node": node, "score": score,
                "sem": float(cos[idx]), "bm25": float(bm25_norm[idx]),
                "chunks": cks,
            })
        return results

    def retrieve_as_text(self, query: str) -> str:
        """Convenience wrapper returning a single flat evidence string."""
        results = self.retrieve(query)
        parts   = []
        for r in results:
            header = f"[Pages {r['node'].page_range[0]}-{r['node'].page_range[1]}]"
            body   = "\n".join(c.page_content for c in r["chunks"])
            parts.append(f"{header}\n{body}")
        return "\n\n".join(parts)
