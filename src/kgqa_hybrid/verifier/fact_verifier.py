"""Module 5: Dual-Head NLI Factuality Consistency Verifier & Constrained Self-Correction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

ABSTENTION_PATTERNS = (
    "证据不足",
    "无法确定",
    "未提及",
    "没有提供",
    "保守拒答",
    "无法从现有",
    "缺乏足够证据",
    "缺乏依据",
    "缺乏足够依据",
    "图谱中未找到",
    "无法确认",
    "无法回答",
    "无法核实",
    "予以拒答",
    "选择拒答",
    "明确拒答",
    "并拒答",
    "因此拒答",
)

LEAD_NO_EVIDENCE_HINTS = (
    "无关",
    "不相关",
    "未找到",
    "未涉及",
    "没有关于",
    "未包含关于",
    "并未包含",
    "不了解",
)


_ABBREV_DOT_RE = re.compile(
    r"(?:"
    r"\b(?:et\s+al|e\.g|i\.e|vs|Dr|Prof|Mr|Mrs|Ms|St|Jr|Sr|Fig|Eq|Sec|Tab|No|Vol|pp|Inc|Ltd|Co|U\.S|U\.K)"
    r"|\b[A-Z]"
    r")\.(?=\s)",
)


def split_atomic_claims(text: str) -> list[str]:
    """Split Chinese/English answer into atomic sentences/clauses while protecting initials & abbreviations."""
    protected = _ABBREV_DOT_RE.sub(lambda m: m.group(0)[:-1] + "\u2060", (text or "").strip())
    raw = re.split(r"[。！？；\n]+|(?<=\.)\s+", protected)
    claims = [
        c.replace("\u2060", ".").strip(" -•*1234567890.、：:")
        for c in raw
        if len(c.replace("\u2060", ".").strip()) >= 6
    ]
    return claims


def is_abstention_text(text: str) -> bool:
    """Classify text as an abstention only if it is short (<90 chars) with abstention wording
    OR its lead sentence explicitly abstains / declares lack of relevant evidence.
    Long factual answers with a trailing caveat (e.g., '...但摘要未提及细节') are NOT abstentions.
    """
    t = (text or "").strip()
    if not t:
        return False
    if not any(p in t for p in ABSTENTION_PATTERNS):
        return False
    if len(t) < 90:
        return True
    first_sent = re.split(r"[。！？\n]+", t, maxsplit=1)[0].strip()
    if any(p in first_sent for p in ABSTENTION_PATTERNS):
        return True
    if any(p in t[:60] for p in ABSTENTION_PATTERNS):
        return True
    if any(h in first_sent for h in LEAD_NO_EVIDENCE_HINTS):
        return True
    return False


@dataclass
class ClaimVerification:
    claim: str
    entail_prob: float
    contrastive_sim: float
    combined_score: float
    supported: bool
    exempt: bool = False
    best_evidence_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "entail_prob": round(float(self.entail_prob), 4),
            "contrastive_sim": round(float(self.contrastive_sim), 4),
            "combined_score": round(float(self.combined_score), 4),
            "supported": self.supported,
            "exempt": self.exempt,
            "best_evidence_id": self.best_evidence_id,
        }


@dataclass
class VerificationReport:
    overall_score: float
    has_hallucination: bool
    is_abstention: bool
    claims: list[ClaimVerification] = field(default_factory=list)
    diagnostic_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": round(float(self.overall_score), 4),
            "has_hallucination": self.has_hallucination,
            "is_abstention": self.is_abstention,
            "claims": [c.to_dict() for c in self.claims],
            "diagnostic_hint": self.diagnostic_hint,
        }


class FactualityContrastiveVerifier(nn.Module):
    """Dual-head factuality verifier:
    Head A: Cross-attention entailment classifier on [evidence; claim]
    Head B: Factuality contrastive projection space pulling supported claims close & pushing hallucinations away
    """

    def __init__(
        self,
        model_name: str = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI",
        proj_dim: int = 256,
        dropout: float = 0.1,
        temperature: float = 0.07,
        contrastive_weight: float = 0.5,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.proj_dim = int(proj_dim)
        self.temperature = float(temperature)
        self.contrastive_weight = float(contrastive_weight)

        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

        hidden = self.config.hidden_size
        self.entail_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.fact_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )

    @staticmethod
    def mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).type_as(last_hidden)
        return (last_hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-9)

    def encode_fact(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(out.last_hidden_state, attention_mask)
        return F.normalize(self.fact_proj(pooled), p=2, dim=-1)

    def predict_entail_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.entail_head(out.last_hidden_state[:, 0, :]).squeeze(-1)

    def forward_train(
        self,
        pos_pair_ids: torch.Tensor,
        pos_pair_mask: torch.Tensor,
        neg_pair_ids: torch.Tensor,
        neg_pair_mask: torch.Tensor,
        ev_ids: torch.Tensor,
        ev_mask: torch.Tensor,
        pos_c_ids: torch.Tensor,
        pos_c_mask: torch.Tensor,
        neg_c_ids: torch.Tensor,
        neg_c_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pos_logits = self.predict_entail_logits(pos_pair_ids, pos_pair_mask)
        neg_logits = self.predict_entail_logits(neg_pair_ids, neg_pair_mask)
        loss_bce = 0.5 * (
            F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
            + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        )

        ev_emb = self.encode_fact(ev_ids, ev_mask)
        pos_emb = self.encode_fact(pos_c_ids, pos_c_mask)
        neg_emb = self.encode_fact(neg_c_ids, neg_c_mask)

        sim_pos = (ev_emb * pos_emb).sum(dim=-1, keepdim=True)
        sim_neg = (ev_emb * neg_emb).sum(dim=-1, keepdim=True)
        pair_logits = torch.cat([sim_pos, sim_neg], dim=-1) / self.temperature
        loss_con = F.cross_entropy(pair_logits, torch.zeros(ev_emb.shape[0], dtype=torch.long, device=ev_emb.device))
        loss_margin = F.relu(0.35 - (sim_pos.squeeze(-1) - sim_neg.squeeze(-1))).mean()

        total = 1.5 * loss_bce + self.contrastive_weight * (loss_con + 0.5 * loss_margin)
        return {"total": total, "bce": loss_bce, "contrastive": loss_con, "margin": loss_margin}

    def save_checkpoint(
        self,
        save_dir: str | Path,
        tokenizer,
        logit_temperature: float = 1.0,
        calibrated_threshold: float | None = None,
    ) -> None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(d / "backbone")
        tokenizer.save_pretrained(d / "backbone")
        torch.save(
            {
                "entail_head": self.entail_head.state_dict(),
                "fact_proj": self.fact_proj.state_dict(),
                "meta": {
                    "model_name": self.model_name,
                    "proj_dim": self.proj_dim,
                    "temperature": self.temperature,
                    "contrastive_weight": self.contrastive_weight,
                    "logit_temperature": float(logit_temperature),
                    "calibrated_threshold": None if calibrated_threshold is None else float(calibrated_threshold),
                },
            },
            d / "heads.pt",
        )

    @classmethod
    def load_checkpoint(
        cls, save_dir: str | Path, device: str | None = None
    ) -> tuple["FactualityContrastiveVerifier", Any, dict[str, Any]]:
        d = Path(save_dir)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(d / "heads.pt", map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        model = cls(
            model_name=str(d / "backbone"),
            proj_dim=meta["proj_dim"],
            temperature=meta["temperature"],
            contrastive_weight=meta["contrastive_weight"],
        )
        model.entail_head.load_state_dict(ckpt["entail_head"])
        model.fact_proj.load_state_dict(ckpt["fact_proj"])
        model.to(dev)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(str(d / "backbone"))
        return model, tokenizer, meta


class FactualityVerifierService:
    """Inference-time atomic claim verification and hallucination diagnostic generator."""

    def __init__(
        self,
        checkpoint_or_model: str | Path = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI",
        device: str | None = None,
        max_length: int = 384,
        entail_weight: float = 0.65,
        verify_threshold: float = 0.50,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = int(max_length)
        self.entail_weight = float(entail_weight)
        self.verify_threshold = float(verify_threshold)
        self.logit_temperature: float = 1.0
        self.calibrated_threshold: float | None = None

        p = Path(checkpoint_or_model)
        if p.exists() and (p / "heads.pt").exists():
            self.model, self.tokenizer, meta = FactualityContrastiveVerifier.load_checkpoint(p, device=self.device)
            self.trained_dual_head = True
            self.logit_temperature = float(meta.get("logit_temperature", 1.0))
            if meta.get("calibrated_threshold") is not None:
                self.calibrated_threshold = float(meta["calibrated_threshold"])
                self.verify_threshold = self.calibrated_threshold
        else:
            # Graceful fallback to pretrained Erlangshen NLI sequence classifier if dual-head ckpt not trained yet
            from transformers import AutoModelForSequenceClassification

            self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_or_model))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_or_model)).to(self.device)
            self.model.eval()
            self.trained_dual_head = False

    @torch.no_grad()
    def _score_pair(self, evidence: str, claim: str) -> tuple[float, float, float]:
        if self.trained_dual_head:
            pair_enc = self.tokenizer(
                evidence,
                claim,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            ev_enc = self.tokenizer(evidence, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            cl_enc = self.tokenizer(claim, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                raw_logit = self.model.predict_entail_logits(pair_enc["input_ids"], pair_enc["attention_mask"])
                entail_prob = float(torch.sigmoid(raw_logit / max(self.logit_temperature, 1e-4)).item())
                ev_emb = self.model.encode_fact(ev_enc["input_ids"], ev_enc["attention_mask"])
                cl_emb = self.model.encode_fact(cl_enc["input_ids"], cl_enc["attention_mask"])
                cos_sim = float((ev_emb * cl_emb).sum(dim=-1).item())
            sim_prob = float((cos_sim + 1.0) / 2.0)
            combined = self.entail_weight * entail_prob + (1.0 - self.entail_weight) * sim_prob
            return entail_prob, sim_prob, combined

        enc = self.tokenizer(
            evidence,
            claim,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
            logits = self.model(**enc).logits.float()
            probs = F.softmax(logits, dim=-1).squeeze(0)
        # Erlangshen-Roberta-110M-NLI labels: 0=contradiction, 1=neutral, 2=entailment
        entail_p = float(probs[2].item()) if probs.numel() >= 3 else float(probs[-1].item())
        neutral_p = float(probs[1].item()) if probs.numel() >= 3 else 0.0
        combined = entail_p + 0.35 * neutral_p
        return entail_p, combined, combined

    def verify_answer(
        self,
        answer_text: str,
        evidences: list[tuple[str, str]],
        threshold: float | None = None,
    ) -> VerificationReport:
        """Verify each atomic claim against a list of (evidence_id, evidence_text) pairs."""
        tau = self.verify_threshold if threshold is None else threshold
        if is_abstention_text(answer_text):
            return VerificationReport(
                overall_score=1.0,
                has_hallucination=False,
                is_abstention=True,
                claims=[],
                diagnostic_hint="模型已执行保守拒答（豁免幻觉误报）。",
            )

        claims = split_atomic_claims(answer_text)
        if not claims:
            return VerificationReport(overall_score=0.0, has_hallucination=True, is_abstention=False, diagnostic_hint="回答为空或不可切分。")
        if not evidences:
            return VerificationReport(
                overall_score=0.0,
                has_hallucination=True,
                is_abstention=False,
                claims=[ClaimVerification(c, 0.0, 0.0, 0.0, False) for c in claims],
                diagnostic_hint="缺乏可用支撑证据，所有陈述均无法核验，应触发保守拒答。",
            )

        checked: list[ClaimVerification] = []
        unsupported_claims: list[str] = []

        for claim in claims:
            if is_abstention_text(claim):
                checked.append(ClaimVerification(claim, 1.0, 1.0, 1.0, True, exempt=True))
                continue

            best = (0.0, 0.0, -1.0, "")
            for ev_id, ev_text in evidences:
                ep, sp, cb = self._score_pair(ev_text, claim)
                if cb > best[2]:
                    best = (ep, sp, cb, ev_id)
            sup = best[2] >= tau
            if not sup:
                unsupported_claims.append(claim)
            checked.append(
                ClaimVerification(
                    claim=claim,
                    entail_prob=best[0],
                    contrastive_sim=best[1],
                    combined_score=max(0.0, best[2]),
                    supported=sup,
                    exempt=False,
                    best_evidence_id=best[3],
                )
            )

        scored_non_exempt = [c.combined_score for c in checked if not c.exempt]
        overall = sum(scored_non_exempt) / len(scored_non_exempt) if scored_non_exempt else 1.0
        min_claim = min(scored_non_exempt) if scored_non_exempt else 1.0
        strict_floor = max(0.28, tau - 0.12)
        has_hal = bool(unsupported_claims) and ((overall < tau) or (min_claim < strict_floor))
        hint = (
            f"检测到 {len(unsupported_claims)} 处陈述与图谱路径或论文证据不一致：{'; '.join(unsupported_claims[:2])}。请仅保留有明确证据支撑的事实并删除编造内容。"
            if has_hal
            else "所有原子陈述均通过多源证据一致性核验。"
        )
        return VerificationReport(
            overall_score=overall,
            has_hallucination=has_hal,
            is_abstention=False,
            claims=checked,
            diagnostic_hint=hint,
        )
