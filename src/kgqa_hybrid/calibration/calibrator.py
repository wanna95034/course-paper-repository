"""Dual-stage Few-Shot Feature Distribution Calibration for KG & Semantic Embeddings.

Adapts HW4's LFCU + Tukey + Top-K Distribution Calibration + CORAL-lite alignment loss from
non-negative CNN visual features to bidirectional Transformer/KG semantic embeddings via
Signed-Tukey Power Transform: sign(z) * (|z| + eps)^lambda.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableFeatureCalibrationUnit(nn.Module):
    """Stage-1 (Training): Geometry-preserving bounded channel-wise dynamic affine calibration unit (LFCU).

    z_tilde = (1 + scale * tanh(gamma(z))) * z + scale * tanh(beta(z)), initialized to exact identity
    so strong pretrained Transformer/BGE manifolds are refined without collapsing unseen novel classes.
    """

    def __init__(self, feat_dim: int, reduction: int = 8, residual_scale: float = 0.15, dropout: float = 0.25) -> None:
        super().__init__()
        hidden = max(feat_dim // reduction, 32)
        self.residual_scale = float(residual_scale)
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1 = nn.Linear(feat_dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, feat_dim * 2)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(self.norm(z))))
        gamma, beta = torch.chunk(self.fc2(h), chunks=2, dim=-1)
        gamma = self.residual_scale * torch.tanh(gamma)
        beta = self.residual_scale * torch.tanh(beta)
        return (1.0 + gamma) * z + beta


def relu_tukey_transform(z: torch.Tensor, lam: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """Original CNN Tukey transform (clips negative dimensions; kept for ablation comparison)."""
    z_pos = F.relu(z)
    if abs(lam) < 1e-8:
        return torch.log(z_pos + eps)
    return torch.pow(z_pos + eps, lam)


def signed_tukey_transform(z: torch.Tensor, lam: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """Signed-Tukey power transform preserving bidirectional sign geometry of Transformer/KG vectors."""
    mag = torch.pow(torch.abs(z) + eps, lam)
    return torch.sign(z) * mag


class DistributionCalibrator(nn.Module):
    """Stage-2 (Inference): Signed-Tukey + Top-K Base-Class Moment & Shrinkage-Covariance Gaussian DC.

    Supports both:
      1. Prototype Moment Transfer (calibrate_prototypes / calibrate_query_embedding)
      2. Shrinkage-Covariance Gaussian Virtual Sample Generation (Yang et al., ICLR 2021 DC)
    """

    def __init__(
        self,
        feat_dim: int,
        use_tukey: bool = True,
        signed_tukey: bool = True,
        tukey_lambda: float = 0.5,
        use_dc: bool = True,
        top_k: int = 4,
        alpha: float = 0.5,
        shrinkage: float = 0.05,
        cov_shrinkage: float = 0.25,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.use_tukey = bool(use_tukey)
        self.signed_tukey = bool(signed_tukey)
        self.tukey_lambda = float(tukey_lambda)
        self.use_dc = bool(use_dc)
        self.top_k = int(top_k)
        self.alpha = float(alpha)
        self.shrinkage = float(shrinkage)
        self.cov_shrinkage = float(cov_shrinkage)

        self.register_buffer("base_means", torch.zeros(0, feat_dim))
        self.register_buffer("base_vars", torch.zeros(0, feat_dim))
        # Non-persistent buffer keeps saved checkpoint compact & compatible with pipeline/engine.py
        self.register_buffer("base_covs", torch.zeros(0, feat_dim, feat_dim), persistent=False)

    def transform(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tukey:
            return z
        if self.signed_tukey:
            return signed_tukey_transform(z, lam=self.tukey_lambda)
        return relu_tukey_transform(z, lam=self.tukey_lambda)

    def fit_base_stats(self, base_features: torch.Tensor, base_labels: torch.Tensor) -> None:
        """Compute and cache per-class mean, diagonal variance, and shrinkage covariance in transformed space."""
        with torch.no_grad():
            z = self.transform(base_features.float())
            classes = torch.unique(base_labels, sorted=True)
            means, variances, covs = [], [], []
            eye = torch.eye(self.feat_dim, device=z.device, dtype=z.dtype)
            for c in classes:
                sub = z[base_labels == c]
                if sub.shape[0] < 2:
                    continue
                mu = sub.mean(dim=0)
                centered = sub - mu
                var = centered.pow(2).mean(dim=0).clamp_min(1e-6)
                emp_cov = (centered.T @ centered) / max(1, sub.shape[0] - 1)
                avg_var = float(torch.trace(emp_cov).item()) / max(1, self.feat_dim)
                # Ledoit-Wolf style convex shrinkage toward scaled identity for positive definiteness
                shrunk_cov = (1.0 - self.cov_shrinkage) * emp_cov + self.cov_shrinkage * max(avg_var, 1e-4) * eye
                means.append(mu)
                variances.append(var)
                covs.append(shrunk_cov)
            if means:
                self.base_means = torch.stack(means, dim=0).to(z.device)
                self.base_vars = torch.stack(variances, dim=0).to(z.device)
                self.base_covs = torch.stack(covs, dim=0).to(z.device)

    def _topk_base_weights(self, query_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_norm = F.normalize(self.base_means, p=2, dim=-1)
        q_norm = F.normalize(query_mean.unsqueeze(0), p=2, dim=-1)
        dists = torch.cdist(q_norm, base_norm).squeeze(0)
        k = min(self.top_k, self.base_means.shape[0])
        topk_d, topk_idx = torch.topk(dists, k=k, largest=False)
        weights = F.softmax(-topk_d * 5.0, dim=0)
        return weights, topk_idx

    def calibrate_prototypes(self, support_feats: torch.Tensor, support_labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calibrate few-shot novel class prototypes using Top-K base-class moment transfer."""
        z = self.transform(support_feats.float())
        classes = torch.unique(support_labels, sorted=True)
        cal_means = []
        cal_vars = []

        has_base = self.use_dc and self.base_means.shape[0] > 0

        for c in classes:
            sub = z[support_labels == c]
            emp_mean = sub.mean(dim=0)
            emp_var = sub.var(dim=0, unbiased=False) if sub.shape[0] > 1 else torch.zeros_like(emp_mean)

            if not has_base:
                cal_means.append(emp_mean)
                cal_vars.append(emp_var + self.shrinkage)
                continue

            weights, topk_idx = self._topk_base_weights(emp_mean)
            prior_mean = (weights.unsqueeze(-1) * self.base_means[topk_idx]).sum(dim=0)
            prior_var = (weights.unsqueeze(-1) * self.base_vars[topk_idx]).sum(dim=0)

            shot_scale = float(sub.shape[0]) / (float(sub.shape[0]) + self.alpha)
            fused_mean = shot_scale * emp_mean + (1.0 - shot_scale) * prior_mean
            fused_var = (1.0 - self.shrinkage) * prior_var + self.shrinkage * (emp_var + 1e-4)
            cal_means.append(fused_mean)
            cal_vars.append(fused_var)

        return torch.stack(cal_means, dim=0), torch.stack(cal_vars, dim=0)

    def sample_calibrated_features(
        self,
        support_feats: torch.Tensor,
        support_labels: torch.Tensor,
        num_samples: int = 40,
        cov_shrinkage: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate virtual Gaussian samples from shrinkage-calibrated class distributions (Yang et al., ICLR 2021)."""
        z = self.transform(support_feats.float())
        classes = torch.unique(support_labels, sorted=True)
        has_cov = self.use_dc and self.base_means.shape[0] > 0 and self.base_covs.shape[0] == self.base_means.shape[0]
        beta = self.cov_shrinkage if cov_shrinkage is None else float(cov_shrinkage)
        eye = torch.eye(self.feat_dim, device=z.device, dtype=z.dtype)

        all_feats = [z]
        all_labels = [support_labels]

        for c in classes:
            sub = z[support_labels == c]
            emp_mean = sub.mean(dim=0)
            if has_cov:
                weights, topk_idx = self._topk_base_weights(emp_mean)
                prior_mean = (weights.unsqueeze(-1) * self.base_means[topk_idx]).sum(dim=0)
                prior_cov = torch.einsum("k,kij->ij", weights, self.base_covs[topk_idx])
                shot_scale = float(sub.shape[0]) / (float(sub.shape[0]) + self.alpha)
                cal_mean = shot_scale * emp_mean + (1.0 - shot_scale) * prior_mean
                diag_var = torch.diag(torch.diagonal(prior_cov).clamp_min(1e-5))
                cal_cov = (1.0 - beta) * prior_cov + beta * diag_var + (self.shrinkage * 1e-2) * eye
            else:
                cal_mean = emp_mean
                var = sub.var(dim=0, unbiased=False).clamp_min(1e-4) if sub.shape[0] > 1 else torch.full_like(emp_mean, 1e-3)
                cal_cov = torch.diag(var) + 1e-4 * eye

            # Cholesky sampling in float32 with jitter fallback for strict numerical stability
            cal_cov = 0.5 * (cal_cov + cal_cov.T)
            try:
                chol = torch.linalg.cholesky(cal_cov)
            except RuntimeError:
                chol = torch.linalg.cholesky(cal_cov + 1e-2 * eye)

            eps = torch.randn((num_samples, self.feat_dim), device=z.device, dtype=z.dtype, generator=generator)
            virt = cal_mean.unsqueeze(0) + eps @ chol.T
            all_feats.append(virt)
            all_labels.append(torch.full((num_samples,), int(c.item()), dtype=support_labels.dtype, device=z.device))

        return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)

    def classify_with_gaussian_dc(
        self,
        support_feats: torch.Tensor,
        support_labels: torch.Tensor,
        query_feats: torch.Tensor,
        num_samples: int = 40,
        cov_shrinkage: float | None = None,
        reg: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Fit an L2-regularized multi-class linear classifier on real + Gaussian virtual samples and predict queries."""
        aug_x, aug_y = self.sample_calibrated_features(
            support_feats,
            support_labels,
            num_samples=num_samples,
            cov_shrinkage=cov_shrinkage,
            generator=generator,
        )
        q_z = self.transform(query_feats.float())

        aug_norm = F.normalize(aug_x, p=2, dim=-1)
        q_norm = F.normalize(q_z, p=2, dim=-1)

        classes = torch.unique(support_labels, sorted=True)
        n_way = len(classes)
        # Dual-space ridge regression (N x N solve, very fast since N ~ 200-250 < D=768)
        label_map = {int(c.item()): idx for idx, c in enumerate(classes)}
        mapped = torch.tensor([label_map[int(y.item())] for y in aug_y], device=aug_x.device, dtype=torch.long)
        Y_onehot = F.one_hot(mapped, num_classes=n_way).float()

        gram = aug_norm @ aug_norm.T
        n_tot = gram.shape[0]
        dual_w = torch.linalg.solve(gram + float(reg) * torch.eye(n_tot, device=aug_x.device, dtype=aug_x.dtype), Y_onehot)
        logits = (q_norm @ aug_norm.T) @ dual_w
        pred_idx = logits.argmax(dim=-1)
        return classes[pred_idx]

    def calibrate_query_embedding(self, z: torch.Tensor, blend: float = 0.05) -> torch.Tensor:
        """Calibrate individual long-tail query/entity embedding toward nearest Top-K base manifold."""
        zt = self.transform(z.float())
        if not self.use_dc or self.base_means.shape[0] == 0 or blend <= 0.0:
            return F.normalize(zt, p=2, dim=-1)
        z_norm = F.normalize(zt, p=2, dim=-1)
        base_norm = F.normalize(self.base_means, p=2, dim=-1)
        dists = torch.cdist(z_norm, base_norm)
        k = min(self.top_k, self.base_means.shape[0])
        topk_d, topk_idx = torch.topk(dists, k=k, largest=False, dim=-1)
        weights = F.softmax(-topk_d * 5.0, dim=-1)
        prior = torch.einsum("bk,bkd->bd", weights, self.base_means[topk_idx])
        fused = (1.0 - blend) * zt + blend * prior
        return F.normalize(fused, p=2, dim=-1)


class AlignedCalibrationLoss(nn.Module):
    """Cosine temperature cross-entropy + CORAL-lite statistical moment alignment + identity anchor."""

    def __init__(
        self,
        temperature: float = 12.0,
        align_weight: float = 0.15,
        var_weight: float = 0.5,
        id_anchor_weight: float = 1.2,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.align_weight = float(align_weight)
        self.var_weight = float(var_weight)
        self.id_anchor_weight = float(id_anchor_weight)

    def forward(
        self,
        support_z: torch.Tensor,
        support_y: torch.Tensor,
        query_z: torch.Tensor,
        query_y: torch.Tensor,
        support_raw: torch.Tensor | None = None,
        query_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        classes = torch.unique(support_y, sorted=True)
        prototypes = torch.stack([support_z[support_y == c].mean(dim=0) for c in classes], dim=0)
        p_norm = F.normalize(prototypes, p=2, dim=-1)
        q_norm = F.normalize(query_z, p=2, dim=-1)

        logits = self.temperature * (q_norm @ p_norm.T)
        label_map = {int(c.item()): idx for idx, c in enumerate(classes)}
        mapped_y = torch.tensor([label_map[int(y.item())] for y in query_y], device=query_z.device, dtype=torch.long)
        ce_loss = F.cross_entropy(logits, mapped_y)

        align_terms = []
        for c in classes:
            s_c = F.normalize(support_z[support_y == c], p=2, dim=-1)
            q_c = F.normalize(query_z[query_y == c], p=2, dim=-1)
            if s_c.shape[0] == 0 or q_c.shape[0] == 0:
                continue
            mu_s, mu_q = s_c.mean(dim=0), q_c.mean(dim=0)
            mean_diff = F.mse_loss(mu_s, mu_q)
            if s_c.shape[0] > 1 and q_c.shape[0] > 1:
                std_s = torch.sqrt(s_c.var(dim=0, unbiased=False) + 1e-6)
                std_q = torch.sqrt(q_c.var(dim=0, unbiased=False) + 1e-6)
                var_diff = F.mse_loss(std_s, std_q)
            else:
                var_diff = torch.tensor(0.0, device=query_z.device)
            align_terms.append(mean_diff + self.var_weight * var_diff)

        align_loss = torch.stack(align_terms).mean() if align_terms else torch.tensor(0.0, device=query_z.device)
        if support_raw is not None and query_raw is not None and self.id_anchor_weight > 0.0:
            id_loss = F.mse_loss(support_z, support_raw) + F.mse_loss(query_z, query_raw)
        else:
            id_loss = torch.tensor(0.0, device=query_z.device)

        total = ce_loss + self.align_weight * align_loss + self.id_anchor_weight * id_loss
        return total, {
            "ce": float(ce_loss.item()),
            "align": float(align_loss.item()),
            "id_anchor": float(id_loss.item()),
            "total": float(total.item()),
        }


def compute_drift_metrics(
    novel_feats: np.ndarray,
    novel_labels: np.ndarray,
    base_means: np.ndarray,
) -> dict[str, float]:
    """Compute distribution drift diagnostics: base_dist_l2, scale-invariant Fisher ratio, mean |skew|."""
    x = np.asarray(novel_feats, dtype=np.float64)
    y = np.asarray(novel_labels)
    b = np.asarray(base_means, dtype=np.float64)

    # Channel absolute skewness (raw before L2 norm)
    ch_mean = x.mean(axis=0, keepdims=True)
    ch_std = x.std(axis=0, keepdims=True) + 1e-6
    skew = np.mean(((x - ch_mean) / ch_std) ** 3, axis=0)
    mean_abs_skew = float(np.mean(np.abs(skew)))

    # L2-normalized features for manifold distance & Fisher ratio
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)

    classes = np.unique(y)
    centroids = []
    within_scatters = []
    for c in classes:
        sub = xn[y == c]
        if len(sub) == 0:
            continue
        mu = sub.mean(axis=0)
        centroids.append(mu)
        within_scatters.append(float(np.mean(np.sum((sub - mu) ** 2, axis=1))))

    centroids_arr = np.stack(centroids, axis=0)
    global_mean = centroids_arr.mean(axis=0)
    between = float(np.mean(np.sum((centroids_arr - global_mean) ** 2, axis=1)))
    within = float(np.mean(within_scatters)) + 1e-8
    fisher_ratio = between / within

    # Nearest base-class centroid distance (base_dist_l2)
    c_norm = centroids_arr / np.maximum(np.linalg.norm(centroids_arr, axis=1, keepdims=True), 1e-8)
    dist_mat = np.linalg.norm(c_norm[:, None, :] - bn[None, :, :], axis=-1)
    base_dist_l2 = float(np.mean(np.min(dist_mat, axis=1)))

    return {
        "base_dist_l2": round(base_dist_l2, 4),
        "fisher_ratio": round(fisher_ratio, 4),
        "mean_abs_skewness": round(mean_abs_skew, 4),
    }
