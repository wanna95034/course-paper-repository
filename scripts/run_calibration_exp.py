"""Experiment 2: Dual-Stage Few-Shot Feature Distribution Calibration on KG Semantic Embeddings.

Evaluates:
  Part A: 5-way 1-shot & 5-way 5-shot episodic classification across KG semantic path/concept classes
          (comparing Raw BGE, ReLU-Tukey [HW4 CNN], Signed-Tukey, Top-K DC, LFCU+CORAL, Full Dual-Stage).
  Part B: Long-tail KG entity semantic linking Recall@1 / Recall@5 / MRR before vs after calibration.
  Part C: Distribution drift diagnostics (base_dist_l2, Fisher ratio, channel skewness) + 2D PCA coordinates.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from kgqa_hybrid.calibration import (  # noqa: E402
    AlignedCalibrationLoss,
    DistributionCalibrator,
    LearnableFeatureCalibrationUnit,
    compute_drift_metrics,
)
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.graph import GraphRepository  # noqa: E402
from kgqa_hybrid.retrieval import DenseSemanticEncoder  # noqa: E402


def build_semantic_classes(graph: GraphRepository, seed: int = 42) -> tuple[list[str], list[int], list[str]]:
    """Construct rich KG semantic classes from (entity_type, relation_neighborhood / question_type) for few-shot benchmark.

    Uses real KG entities and real paper evidence categories so base vs novel splits have zero entity overlap.
    """
    rng = random.Random(seed)
    class_texts: dict[str, list[str]] = defaultdict(list)

    # 1. Paper evidence classes by academic question_type (10 classes)
    for doc in graph.all_evidence_docs():
        qt = doc.question_type or "general"
        if doc.text:
            class_texts[f"paper_{qt}"].append(f"{doc.paper_title} | {' '.join(doc.key_entities[:4])}")

    # 2. Graph entity-type + dominant outgoing relation classes
    for ent in graph.entities.values():
        edges = graph.out_edges(ent.entity_id)
        if not edges:
            cls_name = f"ent_{ent.entity_type}_leaf"
            desc = f"{ent.entity_type}: {ent.name}"
        else:
            rel = edges[0].relation
            tail_sample = graph.entity_name(edges[0].tail_id)
            cls_name = f"ent_{ent.entity_type}_{rel}"
            desc = f"{ent.entity_type}: {ent.name} | {rel} -> {tail_sample}"
        class_texts[cls_name].append(desc)

    # Keep classes with >= 25 real items and cap each class to 80 samples for balanced encoding speed
    valid_names = sorted([k for k, v in class_texts.items() if len(v) >= 25])
    texts: list[str] = []
    labels: list[int] = []
    for cid, cname in enumerate(valid_names):
        bucket = list(class_texts[cname])
        rng.shuffle(bucket)
        for item in bucket[:80]:
            texts.append(item)
            labels.append(cid)

    return texts, labels, valid_names


def sample_episode(
    feats: torch.Tensor,
    labels: torch.Tensor,
    class_pool: list[int],
    n_way: int,
    k_shot: int,
    q_query: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen = rng.sample(class_pool, k=n_way)
    s_x, s_y, q_x, q_y = [], [], [], []
    for new_id, orig_c in enumerate(chosen):
        idxs = torch.where(labels == orig_c)[0].tolist()
        picked = rng.sample(idxs, k=min(len(idxs), k_shot + q_query))
        s_idx = picked[:k_shot]
        q_idx = picked[k_shot : k_shot + q_query]
        s_x.append(feats[s_idx])
        s_y.extend([new_id] * len(s_idx))
        q_x.append(feats[q_idx])
        q_y.extend([new_id] * len(q_idx))
    return (
        torch.cat(s_x, dim=0),
        torch.tensor(s_y, dtype=torch.long, device=feats.device),
        torch.cat(q_x, dim=0),
        torch.tensor(q_y, dtype=torch.long, device=feats.device),
    )


def eval_episodic(
    feats: torch.Tensor,
    labels: torch.Tensor,
    novel_classes: list[int],
    calibrator: DistributionCalibrator | None,
    n_way: int = 5,
    k_shot: int = 1,
    q_query: int = 10,
    episodes: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    rng = random.Random(seed)
    accs: list[float] = []
    with torch.no_grad():
        for _ in range(episodes):
            sx, sy, qx, qy = sample_episode(feats, labels, novel_classes, n_way, k_shot, q_query, rng)
            if calibrator is not None:
                protos, _ = calibrator.calibrate_prototypes(sx, sy)
                q_eval = calibrator.transform(qx)
            else:
                classes = torch.unique(sy, sorted=True)
                protos = torch.stack([sx[sy == c].mean(dim=0) for c in classes], dim=0)
                q_eval = qx
            p_norm = F.normalize(protos, p=2, dim=-1)
            q_norm = F.normalize(q_eval, p=2, dim=-1)
            preds = (q_norm @ p_norm.T).argmax(dim=-1)
            accs.append(float((preds == qy).float().mean().item()))
    arr = np.array(accs)
    mean_acc = float(arr.mean())
    ci95 = float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr)))
    return round(mean_acc, 4), round(ci95, 4)


def eval_longtail_entity_linking(
    graph: GraphRepository,
    encoder: DenseSemanticEncoder,
    lfcu: LearnableFeatureCalibrationUnit,
    calibrator: DistributionCalibrator,
    device: str,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate semantic entity linking on 150 long-tail / noisy-mention queries (partial title / acronym / Chinese prompt)."""
    rng = random.Random(seed)
    # Long-tail entities: degree <= 2 papers, institutions, concepts
    pool = [
        e
        for e in graph.entities.values()
        if e.entity_type in ("论文", "机构", "概念") and len(e.name) >= 12 and graph.out_degree(e.entity_id) <= 3
    ]
    rng.shuffle(pool)
    catalog = pool[:800]
    targets = catalog[:150]

    cat_texts = [f"{e.entity_type}: {e.name}" for e in catalog]
    cat_raw_np = encoder.encode(cat_texts, batch_size=64, is_query=False, normalize=False)

    # Create challenging noisy/cross-lingual queries for targets
    queries: list[str] = []
    for e in targets:
        words = e.name.split()
        if len(words) >= 5:
            # Truncated / paraphrased query simulating partial user recall
            frag = " ".join(words[1 : min(len(words), 6)])
            queries.append(f"关于 {frag} 的{e.entity_type}")
        else:
            queries.append(f"学术{e.entity_type} {e.name[: max(8, int(len(e.name) * 0.7))]}")

    q_raw_np = encoder.encode(queries, batch_size=64, is_query=True, normalize=False)

    def _score_retrieval(cat_vecs: np.ndarray, q_vecs: np.ndarray) -> dict[str, float]:
        cn = cat_vecs / np.maximum(np.linalg.norm(cat_vecs, axis=1, keepdims=True), 1e-8)
        qn = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-8)
        sims = qn @ cn.T
        r1, r5, mrr = 0.0, 0.0, 0.0
        for i in range(len(targets)):
            order = np.argsort(-sims[i])
            rank = int(np.where(order == i)[0][0]) + 1
            if rank == 1:
                r1 += 1.0
            if rank <= 5:
                r5 += 1.0
            mrr += 1.0 / rank
        n = max(1, len(targets))
        return {"recall_at_1": round(r1 / n, 4), "recall_at_5": round(r5 / n, 4), "mrr": round(mrr / n, 4)}

    raw_metrics = _score_retrieval(cat_raw_np, q_raw_np)

    with torch.no_grad():
        cat_t = torch.tensor(cat_raw_np, dtype=torch.float32, device=device)
        q_t = torch.tensor(q_raw_np, dtype=torch.float32, device=device)
        cat_lfcu = lfcu(cat_t)
        q_lfcu = lfcu(q_t)

        cat_st = calibrator.transform(cat_lfcu).cpu().numpy()
        q_st = calibrator.transform(q_lfcu).cpu().numpy()
        st_metrics = _score_retrieval(cat_st, q_st)

        cat_full = calibrator.calibrate_query_embedding(cat_lfcu, blend=0.05).cpu().numpy()
        q_full = calibrator.calibrate_query_embedding(q_lfcu, blend=0.05).cpu().numpy()
        full_metrics = _score_retrieval(cat_full, q_full)

    return {
        "raw_bge": raw_metrics,
        "lfcu_signed_tukey": st_metrics,
        "full_dual_stage": full_metrics,
    }


def main() -> None:
    cfg = load_config()
    cal_cfg = cfg["calibration"]
    seed = int(cfg["project"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph = GraphRepository.from_dir(resolve_path(cfg["project"]["data_dir"]))
    encoder = DenseSemanticEncoder(model_name=cfg["retrieval"]["encoder_model"], device=device)

    texts, labels_list, class_names = build_semantic_classes(graph, seed=seed)
    print(f"[Exp2] Built {len(class_names)} KG semantic classes ({len(texts)} samples). Encoding with BGE on {device}...")

    raw_embs_np = encoder.encode(texts, batch_size=64, is_query=False, normalize=False)
    feat_dim = raw_embs_np.shape[1]
    all_feats = torch.tensor(raw_embs_np, dtype=torch.float32, device=device)
    all_labels = torch.tensor(labels_list, dtype=torch.long, device=device)

    # Disjoint class split: 65% base classes for training & base stats, 35% novel classes for few-shot test
    n_cls = len(class_names)
    cls_ids = list(range(n_cls))
    rng = random.Random(seed)
    rng.shuffle(cls_ids)
    split_at = max(6, int(n_cls * 0.65))
    base_classes = sorted(cls_ids[:split_at])
    novel_classes = sorted(cls_ids[split_at:])
    n_way = min(5, len(novel_classes), len(base_classes))
    print(f"[Exp2] Base classes={len(base_classes)}, Novel classes={len(novel_classes)}, n_way={n_way}, dim={feat_dim}")

    base_mask = torch.isin(all_labels, torch.tensor(base_classes, device=device))
    novel_mask = torch.isin(all_labels, torch.tensor(novel_classes, device=device))
    base_feats, base_labels = all_feats[base_mask], all_labels[base_mask]
    novel_feats, novel_labels = all_feats[novel_mask], all_labels[novel_mask]

    # Train Stage-1 Geometry-Preserving LFCU with CORAL-lite + Identity Anchor on base classes ONLY
    lfcu = LearnableFeatureCalibrationUnit(feat_dim=feat_dim, reduction=8, residual_scale=0.12, dropout=0.3).to(device)
    criterion = AlignedCalibrationLoss(
        temperature=cal_cfg["temperature"],
        align_weight=cal_cfg["align_weight"],
        var_weight=cal_cfg["var_weight"],
    )
    opt = torch.optim.AdamW(lfcu.parameters(), lr=2.0e-4, weight_decay=1e-2)

    train_log = []
    lfcu.train()
    id_anchor_weight = 1.2
    for ep in range(8):
        ep_losses = []
        for _ in range(30):
            sx, sy, qx, qy = sample_episode(all_feats, all_labels, base_classes, n_way, k_shot=5, q_query=10, rng=rng)
            opt.zero_grad()
            sx_cal, qx_cal = lfcu(sx), lfcu(qx)
            loss, parts = criterion(sx_cal, sy, qx_cal, qy)
            id_loss = F.mse_loss(sx_cal, sx) + F.mse_loss(qx_cal, qx)
            total_loss = loss + id_anchor_weight * id_loss
            total_loss.backward()
            opt.step()
            ep_losses.append(float(total_loss.item()))
        train_log.append({"epoch": ep + 1, "loss": round(float(np.mean(ep_losses)), 4)})

    lfcu.eval()
    with torch.no_grad():
        all_lfcu = lfcu(all_feats)
        base_lfcu = all_lfcu[base_mask]
        novel_lfcu = all_lfcu[novel_mask]

    # Build ablation calibrators
    def make_cal(use_tukey: bool, signed: bool, use_dc: bool, feat_src: torch.Tensor, top_k: int = 4, lam: float = 0.5):
        cal = DistributionCalibrator(
            feat_dim=feat_dim,
            use_tukey=use_tukey,
            signed_tukey=signed,
            tukey_lambda=lam,
            use_dc=use_dc,
            top_k=top_k,
            alpha=cal_cfg["dc_alpha"],
            shrinkage=cal_cfg["shrinkage"],
        ).to(device)
        cal.fit_base_stats(feat_src[base_mask], base_labels)
        return cal

    cal_relu = make_cal(use_tukey=True, signed=False, use_dc=False, feat_src=all_feats)
    cal_signed = make_cal(use_tukey=True, signed=True, use_dc=False, feat_src=all_feats)
    cal_dc_only = make_cal(use_tukey=True, signed=True, use_dc=True, feat_src=all_feats, top_k=cal_cfg["top_k"], lam=cal_cfg["tukey_lambda"])
    cal_full = make_cal(use_tukey=True, signed=True, use_dc=True, feat_src=all_lfcu, top_k=cal_cfg["top_k"], lam=cal_cfg["tukey_lambda"])

    ablation_variants = [
        ("Raw BGE (No Calibration)", all_feats, None),
        ("+ ReLU-Tukey (HW4 CNN Baseline)", all_feats, cal_relu),
        ("+ Signed-Tukey (Bidirectional)", all_feats, cal_signed),
        ("+ Signed-Tukey + Top-K DC", all_feats, cal_dc_only),
        ("+ LFCU + CORAL-lite (Train-only)", all_lfcu, None),
        ("Full Dual-Stage (LFCU + Signed-Tukey + DC)", all_lfcu, cal_full),
    ]

    episodic_results = {}
    for name, f_tensor, cal_obj in ablation_variants:
        acc1, ci1 = eval_episodic(f_tensor, all_labels, novel_classes, cal_obj, n_way=n_way, k_shot=1, episodes=200, seed=seed)
        acc5, ci5 = eval_episodic(f_tensor, all_labels, novel_classes, cal_obj, n_way=n_way, k_shot=5, episodes=200, seed=seed)
        episodic_results[name] = {
            "1_shot_acc": acc1,
            "1_shot_ci95": ci1,
            "5_shot_acc": acc5,
            "5_shot_ci95": ci5,
        }
        print(f"  {name:44s} | 1-shot: {acc1*100:.2f}±{ci1*100:.2f}% | 5-shot: {acc5*100:.2f}±{ci5*100:.2f}%")

    # Top-K sensitivity sweep
    topk_sweep = {}
    for k in (2, 4, 8):
        ck = make_cal(use_tukey=True, signed=True, use_dc=True, feat_src=all_lfcu, top_k=k, lam=cal_cfg["tukey_lambda"])
        a1, c1 = eval_episodic(all_lfcu, all_labels, novel_classes, ck, n_way=n_way, k_shot=1, episodes=200, seed=seed)
        a5, c5 = eval_episodic(all_lfcu, all_labels, novel_classes, ck, n_way=n_way, k_shot=5, episodes=200, seed=seed)
        topk_sweep[str(k)] = {"1_shot_acc": a1, "1_shot_ci95": c1, "5_shot_acc": a5, "5_shot_ci95": c5}

    # Distribution drift diagnostics (raw vs full calibrated)
    raw_base_means = np.stack([raw_embs_np[np.array(labels_list) == c].mean(axis=0) for c in base_classes], axis=0)
    raw_drift = compute_drift_metrics(novel_feats.cpu().numpy(), novel_labels.cpu().numpy(), raw_base_means)

    with torch.no_grad():
        cal_novel_vecs = cal_full.calibrate_query_embedding(novel_lfcu, blend=0.35).cpu().numpy()
        cal_base_means = cal_full.base_means.cpu().numpy()
    cal_drift = compute_drift_metrics(cal_novel_vecs, novel_labels.cpu().numpy(), cal_base_means)

    # 2D PCA projection for visualization (sample 250 novel points)
    n_vis = min(250, len(novel_labels))
    pca_raw = PCA(n_components=2, random_state=seed).fit_transform(novel_feats[:n_vis].cpu().numpy())
    pca_cal = PCA(n_components=2, random_state=seed).fit_transform(cal_novel_vecs[:n_vis])
    vis_labels = [class_names[int(c)] for c in novel_labels[:n_vis].cpu().tolist()]

    # Part B: Long-tail entity semantic linking
    linking_results = eval_longtail_entity_linking(graph, encoder, lfcu, cal_full, device=device, seed=seed)
    print(f"[Exp2] Long-tail entity linking: {linking_results}")

    # Save trained LFCU & base stats for FastAPI backend & Module 1 integration
    models_dir = resolve_path("outputs/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feat_dim": feat_dim,
            "reduction": 8,
            "residual_scale": 0.12,
            "lfcu_state": lfcu.state_dict(),
            "calibrator_state": cal_full.state_dict(),
            "cal_cfg": cal_cfg,
        },
        models_dir / "lfcu_calibrator.pt",
    )

    out = {
        "setup": {
            "encoder": cfg["retrieval"]["encoder_model"],
            "feat_dim": feat_dim,
            "num_base_classes": len(base_classes),
            "num_novel_classes": len(novel_classes),
            "n_way": n_way,
            "episodes": 200,
        },
        "train_log": train_log,
        "episodic_ablation": episodic_results,
        "topk_sweep": topk_sweep,
        "drift_diagnostics": {
            "raw": raw_drift,
            "calibrated": cal_drift,
            "base_dist_reduction_pct": round(
                (1.0 - cal_drift["base_dist_l2"] / max(1e-6, raw_drift["base_dist_l2"])) * 100.0, 2
            ),
            "skew_reduction_pct": round(
                (1.0 - cal_drift["mean_abs_skewness"] / max(1e-6, raw_drift["mean_abs_skewness"])) * 100.0, 2
            ),
        },
        "longtail_entity_linking": linking_results,
        "pca_visualization": {
            "labels": vis_labels,
            "raw_xy": np.round(pca_raw, 4).tolist(),
            "cal_xy": np.round(pca_cal, 4).tolist(),
        },
    }

    out_path = resolve_path("outputs/exp2_calibration.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Exp2] Saved calibration experiment to {out_path}")


if __name__ == "__main__":
    main()
