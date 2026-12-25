"""Module 4: Contrastive bi-encoder (BGE-zh) and cross-encoder reranker (BGE-reranker) with noise filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class RetrievedEvidence:
    doc_id: str
    paper_id: str
    paper_title: str
    text: str
    retrieval_score: float
    rerank_score: float
    kept: bool
    is_noise: bool = False
    source: str = "paper_abstract"

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "text": self.text,
            "retrieval_score": round(float(self.retrieval_score), 4),
            "rerank_score": round(float(self.rerank_score), 4),
            "kept": self.kept,
            "is_noise": self.is_noise,
            "source": self.source,
        }


class DenseSemanticEncoder:
    """Wrapper around BAAI/bge-base-zh-v1.5 for batched normalized embeddings."""

    QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-zh-v1.5",
        device: str | None = None,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        is_query: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        inputs_text = [f"{self.QUERY_PREFIX}{t}" if is_query else t for t in texts]
        all_embs: list[np.ndarray] = []
        for i in range(0, len(inputs_text), batch_size):
            batch = inputs_text[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                out = self.model(**enc)
                cls_emb = out.last_hidden_state[:, 0, :].float()
            if normalize:
                cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            all_embs.append(cls_emb.cpu().numpy())
        return np.vstack(all_embs)


class ContrastiveCrossReranker(nn.Module):
    """Cross-encoder reranker trained with Listwise InfoNCE + Margin Ranking + Calibrated BCE."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        temperature: float = 0.20,
        margin: float = 0.30,
        bce_weight: float = 0.80,
        label_smoothing: float = 0.05,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.temperature = float(temperature)
        self.margin = float(margin)
        self.bce_weight = float(bce_weight)
        self.label_smoothing = float(label_smoothing)
        self.encoder = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def forward_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)

    def compute_contrastive_loss(self, logits_grouped: torch.Tensor) -> dict[str, torch.Tensor]:
        """logits_grouped: [B, 1 + K_neg], column 0 is positive evidence, columns 1.. are hard negatives."""
        bsz, num_cand = logits_grouped.shape
        targets = torch.zeros(bsz, dtype=torch.long, device=logits_grouped.device)
        loss_infonce = F.cross_entropy(logits_grouped / self.temperature, targets)

        probs = torch.sigmoid(logits_grouped)
        pos_p = probs[:, :1]
        neg_p = probs[:, 1:]
        loss_margin = F.relu(self.margin - (pos_p - neg_p)).mean()

        eps = self.label_smoothing
        bce_labels = torch.full_like(logits_grouped, eps)
        bce_labels[:, 0] = 1.0 - eps
        pos_weight = torch.tensor([1.5], device=logits_grouped.device)
        loss_bce = F.binary_cross_entropy_with_logits(logits_grouped, bce_labels, pos_weight=pos_weight)

        total = 0.5 * loss_infonce + 0.5 * loss_margin + self.bce_weight * loss_bce
        return {"total": total, "infonce": loss_infonce, "margin": loss_margin, "bce": loss_bce}

    def save_pretrained(self, save_dir: str | Path, tokenizer) -> None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(d)
        tokenizer.save_pretrained(d)


class RerankerInferenceService:
    """Batched cross-encoder scoring and threshold-based noise filtering + abstention gating."""

    def __init__(
        self,
        model_path_or_name: str | Path = "BAAI/bge-reranker-base",
        device: str | None = None,
        max_length: int = 384,
        score_threshold: float = 0.30,
        reject_threshold: float = 0.20,
        top_k_keep: int = 3,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = int(max_length)
        self.score_threshold = float(score_threshold)
        self.reject_threshold = float(reject_threshold)
        self.top_k_keep = int(top_k_keep)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path_or_name))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path_or_name)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_pairs(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        for i in range(0, len(passages), batch_size):
            batch_p = passages[i : i + batch_size]
            enc = self.tokenizer(
                [query] * len(batch_p),
                batch_p,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                logits = self.model(**enc).logits.squeeze(-1).float()
            probs = torch.sigmoid(logits).cpu().tolist()
            if isinstance(probs, float):
                probs = [probs]
            scores.extend(float(p) for p in probs)
        return scores

    def filter_and_rank(
        self,
        query: str,
        candidates: list[RetrievedEvidence],
        score_threshold: float | None = None,
        reject_threshold: float | None = None,
        top_k_keep: int | None = None,
    ) -> tuple[list[RetrievedEvidence], bool]:
        """Return (ranked_candidates_with_kept_flags, should_abstain)."""
        if not candidates:
            return [], True

        tau_rerank = self.score_threshold if score_threshold is None else score_threshold
        tau_reject = self.reject_threshold if reject_threshold is None else reject_threshold
        k_keep = self.top_k_keep if top_k_keep is None else top_k_keep

        scores = self.score_pairs(query, [c.text for c in candidates])
        ranked: list[RetrievedEvidence] = []
        for cand, sc in zip(candidates, scores):
            ranked.append(
                RetrievedEvidence(
                    doc_id=cand.doc_id,
                    paper_id=cand.paper_id,
                    paper_title=cand.paper_title,
                    text=cand.text,
                    retrieval_score=cand.retrieval_score,
                    rerank_score=sc,
                    kept=False,
                    is_noise=cand.is_noise,
                    source=cand.source,
                )
            )
        ranked.sort(key=lambda c: c.rerank_score, reverse=True)

        top1 = ranked[0].rerank_score
        if top1 < tau_reject:
            return ranked, True

        kept_count = 0
        for item in ranked:
            if item.rerank_score >= tau_rerank and kept_count < k_keep:
                item.kept = True
                kept_count += 1
        # Keep top-1 if between [tau_reject, tau_rerank) to avoid unnecessary over-abstention
        if kept_count == 0:
            ranked[0].kept = True

        return ranked, False
