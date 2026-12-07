"""Semantic Embedding and Grouping Module following Dr. MAMR (ICLR 2026)."""

from typing import List, Dict, Any, Optional
import math
import re
import hashlib


class StepEmbeddingModel:
    """Computes dense vector representations of dialogue steps for semantic grouping.

    Uses Qwen2.5-0.5B when torch/transformers are loaded, or a deterministic
    bag-of-words / character n-gram cosine model as an efficient fallback.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        cosine_threshold: float = 0.90,
        device: str = "cpu",
        use_hf: bool = False,
    ):
        self.model_name = model_name
        self.cosine_threshold = cosine_threshold
        self.device = device
        self._hf_model = None
        self._hf_tokenizer = None
        self._use_hf = False

        if use_hf and model_name:
            self._try_init_hf()

    def _try_init_hf(self):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True, local_files_only=True
            )
            self._hf_model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True,
                local_files_only=True,
            )
            self._use_hf = True
        except Exception:
            self._use_hf = False

    def embed_text(self, text: str) -> List[float]:
        """Returns normalized embedding vector for a given step text."""
        if self._use_hf:
            try:
                import torch
                inputs = self._hf_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                if self.device != "cpu":
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self._hf_model(**inputs)
                    # Mean pooling over token embeddings
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    embeddings = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
                    norm = torch.norm(embeddings, p=2, dim=-1, keepdim=True)
                    normalized = embeddings / torch.clamp(norm, min=1e-9)
                    return normalized.squeeze(0).cpu().tolist()
            except Exception:
                pass

        # Robust normalized n-gram hash vector fallback (dimension 128)
        return self._hash_vector_fallback(text)

    def _hash_vector_fallback(self, text: str, dim: int = 512) -> List[float]:
        """Deterministic normalized feature vector for fast offline / CPU operation."""
        stopwords = {"the", "a", "an", "in", "on", "of", "to", "is", "at", "by", "for", "with", "about"}
        tokens = re.findall(r"\w+", text.lower())
        vec = [0.0] * dim

        for t in tokens:
            weight = 0.2 if t in stopwords else 2.0
            h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16) % dim
            vec[h] += weight

            # Char trigrams for root and morphological matching
            for k in range(len(t) - 2):
                tri = t[k : k + 3]
                h_tri = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16) % dim
                vec[h_tri] += 0.5

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-9:
            vec = [x / norm for x in vec]
        return vec

    def cosine_similarity(self, vec1: Any, vec2: Any) -> float:
        """Computes cosine similarity between two unit vectors (or embeds raw strings first)."""
        if isinstance(vec1, str):
            vec1 = self.embed_text(vec1)
        if isinstance(vec2, str):
            vec2 = self.embed_text(vec2)
        if len(vec1) != len(vec2) or not vec1:
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        return max(-1.0, min(1.0, dot))

    def group_similar_steps(
        self,
        anchor_text: str,
        candidate_texts: List[str],
    ) -> List[int]:
        """Finds all indices in candidate_texts with cosine similarity >= threshold."""
        anchor_vec = self.embed_text(anchor_text)
        group_indices = []
        for i, text in enumerate(candidate_texts):
            c_vec = self.embed_text(text)
            sim = self.cosine_similarity(anchor_vec, c_vec)
            if sim >= self.cosine_threshold:
                group_indices.append(i)
        return group_indices
