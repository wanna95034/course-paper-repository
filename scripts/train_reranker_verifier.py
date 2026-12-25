"""Train Module 4 (Contrastive Cross-Encoder Reranker) and Module 5 (Dual-Head NLI Factuality Verifier) on 8GB GPU."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import kgqa_hybrid  # noqa: E402, F401
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: E402
from kgqa_hybrid.config import load_config, resolve_path  # noqa: E402
from kgqa_hybrid.graph import GraphRepository  # noqa: E402
from kgqa_hybrid.retrieval import ContrastiveCrossReranker  # noqa: E402
from kgqa_hybrid.verifier import FactualityContrastiveVerifier  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RerankerTrainDataset(Dataset):
    def __init__(self, samples: list[dict]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class VerifierTrainDataset(Dataset):
    def __init__(self, samples: list[dict]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def build_reranker_samples(
    rows: list[dict],
    graph: GraphRepository,
    num_neg: int = 3,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    all_docs = [d for d in graph.all_evidence_docs() if d.text]
    by_qtype: dict[str, list] = {}
    for d in all_docs:
        by_qtype.setdefault(d.question_type, []).append(d)

    samples: list[dict] = []
    for r in rows:
        if not r.get("answerable") or not r.get("evidence_sentences"):
            continue
        pos_text = f"Paper: {r['paper_title']}. Evidence: " + " ".join(r["evidence_sentences"])
        # Hard negatives: same question_type different paper + random paper
        same_type = [d for d in by_qtype.get(r["question_type"], []) if d.paper_id != r["paper_id"]]
        neg_texts: list[str] = []
        if same_type:
            picks = rng.sample(same_type, k=min(2, len(same_type)))
            neg_texts.extend(p.text for p in picks)
        while len(neg_texts) < num_neg:
            cand = rng.choice(all_docs)
            if cand.paper_id != r["paper_id"] and cand.text not in neg_texts:
                neg_texts.append(cand.text)
        samples.append({"query": r["question"], "passages": [pos_text] + neg_texts[:num_neg]})
    return samples


def build_verifier_samples(rows: list[dict], seed: int = 42) -> list[dict]:
    """Build paired (evidence, faithful_claim, hallucinated_claim) training tuples with zero leakage."""
    rng = random.Random(seed)
    answerable = [r for r in rows if r.get("answerable") and r.get("evidence_sentences") and r.get("reference_answer")]
    samples: list[dict] = []
    for i, r in enumerate(answerable):
        ev = f"Paper: {r['paper_title']}. " + " ".join(r["evidence_sentences"])
        pos_claim = r["reference_answer"]
        # Negative hallucination construction:
        # Type 1: mismatched factual answer from another paper of same question_type (entity/conclusion hallucination)
        same_type = [x for j, x in enumerate(answerable) if j != i and x["question_type"] == r["question_type"]]
        other = rng.choice(same_type) if same_type else answerable[(i + 1) % len(answerable)]
        if i % 3 == 0:
            # Subtle fabricated metric/contradiction hallucination
            neg_claim = f"该论文《{r['paper_title']}》在 ImageNet-10K 上取得了 99.8% 准确率，并完全摒弃了原有架构。"
        else:
            neg_claim = other["reference_answer"]
        samples.append({"evidence": ev, "pos_claim": pos_claim, "neg_claim": neg_claim})
    return samples


def train_reranker(cfg: dict, graph: GraphRepository, device: str) -> dict:
    r_cfg = cfg["retrieval"]
    train_rows = load_jsonl(resolve_path("data/benchmarks/dataset_b/train.jsonl"))
    val_rows = load_jsonl(resolve_path("data/benchmarks/dataset_b/val.jsonl"))

    train_samples = build_reranker_samples(train_rows, graph, num_neg=3, seed=42)
    val_samples = build_reranker_samples(val_rows, graph, num_neg=3, seed=142)
    print(f"[Train Reranker] train={len(train_samples)}, val={len(val_samples)}, model={r_cfg['reranker_model']}")

    tokenizer = AutoTokenizer.from_pretrained(r_cfg["reranker_model"])
    model = ContrastiveCrossReranker(
        model_name=r_cfg["reranker_model"],
        gradient_checkpointing=bool(r_cfg["gradient_checkpointing"]),
    ).to(device)

    def collate(batch: list[dict]):
        flat_q, flat_p = [], []
        for item in batch:
            for p in item["passages"]:
                flat_q.append(item["query"])
                flat_p.append(p)
        enc = tokenizer(
            flat_q,
            flat_p,
            padding=True,
            truncation=True,
            max_length=int(r_cfg["max_length_reranker"]),
            return_tensors="pt",
        )
        return enc, len(batch), len(batch[0]["passages"])

    loader = DataLoader(RerankerTrainDataset(train_samples), batch_size=int(r_cfg["batch_size_reranker"]), shuffle=True, collate_fn=collate)
    val_loader = DataLoader(RerankerTrainDataset(val_samples), batch_size=8, shuffle=False, collate_fn=collate)

    epochs = int(r_cfg["epochs_reranker"])
    grad_accum = int(r_cfg["grad_accum_reranker"])
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(r_cfg["lr_reranker"]), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and bool(r_cfg["fp16"])))

    best_mrr = -1.0
    history = []
    save_dir = resolve_path("outputs/checkpoints/reranker")

    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        losses = []
        for step, (enc, bsz, n_cand) in enumerate(loader):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda" and bool(r_cfg["fp16"]))):
                logits = model.forward_logits(enc["input_ids"], enc["attention_mask"]).view(bsz, n_cand)
                loss_dict = model.compute_contrastive_loss(logits)
                loss = loss_dict["total"] / grad_accum
            scaler.scale(loss).backward()
            losses.append(float(loss_dict["total"].item()))
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        # Validation MRR & top-1 accuracy + positive/negative score separation
        model.eval()
        mrrs, top1s, pos_scores, neg_scores = [], [], [], []
        with torch.no_grad():
            for enc, bsz, n_cand in val_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", enabled=(device == "cuda" and bool(r_cfg["fp16"]))):
                    logits = model.forward_logits(enc["input_ids"], enc["attention_mask"]).view(bsz, n_cand)
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                for row in probs:
                    pos_scores.append(float(row[0]))
                    neg_scores.extend(float(x) for x in row[1:])
                    order = np.argsort(-row)
                    rank = int(np.where(order == 0)[0][0]) + 1
                    mrrs.append(1.0 / rank)
                    top1s.append(1.0 if rank == 1 else 0.0)

        val_mrr = float(np.mean(mrrs))
        val_top1 = float(np.mean(top1s))
        rec = {
            "epoch": ep + 1,
            "train_loss": round(float(np.mean(losses)), 4),
            "val_mrr": round(val_mrr, 4),
            "val_top1": round(val_top1, 4),
            "val_pos_mean": round(float(np.mean(pos_scores)), 4),
            "val_neg_mean": round(float(np.mean(neg_scores)), 4),
        }
        history.append(rec)
        print(f"  [Reranker ep {ep+1}/{epochs}] {rec}")
        if val_mrr >= best_mrr:
            best_mrr = val_mrr
            model.save_pretrained(save_dir, tokenizer)

    del model
    torch.cuda.empty_cache()
    return {"best_val_mrr": round(best_mrr, 4), "history": history, "checkpoint": str(save_dir)}


def train_verifier(cfg: dict, device: str) -> dict:
    v_cfg = cfg["verifier"]
    train_rows = load_jsonl(resolve_path("data/benchmarks/dataset_b/train.jsonl"))
    val_rows = load_jsonl(resolve_path("data/benchmarks/dataset_b/val.jsonl"))

    train_samples = build_verifier_samples(train_rows, seed=42)
    val_samples = build_verifier_samples(val_rows, seed=142)
    print(f"[Train Verifier] train={len(train_samples)}, val={len(val_samples)}, model={v_cfg['model_name']}")

    tokenizer = AutoTokenizer.from_pretrained(v_cfg["model_name"])
    model = FactualityContrastiveVerifier(
        model_name=v_cfg["model_name"],
        proj_dim=int(v_cfg["proj_dim"]),
        temperature=float(v_cfg["temperature"]),
        contrastive_weight=float(v_cfg["contrastive_weight"]),
        gradient_checkpointing=bool(v_cfg["gradient_checkpointing"]),
    ).to(device)

    max_len = int(v_cfg["max_length"])

    def collate(batch: list[dict]):
        evs = [b["evidence"] for b in batch]
        pos_c = [b["pos_claim"] for b in batch]
        neg_c = [b["neg_claim"] for b in batch]
        return {
            "pos_pair": tokenizer(evs, pos_c, padding=True, truncation=True, max_length=max_len, return_tensors="pt"),
            "neg_pair": tokenizer(evs, neg_c, padding=True, truncation=True, max_length=max_len, return_tensors="pt"),
            "ev": tokenizer(evs, padding=True, truncation=True, max_length=max_len, return_tensors="pt"),
            "pos_c": tokenizer(pos_c, padding=True, truncation=True, max_length=160, return_tensors="pt"),
            "neg_c": tokenizer(neg_c, padding=True, truncation=True, max_length=160, return_tensors="pt"),
        }

    loader = DataLoader(VerifierTrainDataset(train_samples), batch_size=int(v_cfg["batch_size"]), shuffle=True, collate_fn=collate)
    val_loader = DataLoader(VerifierTrainDataset(val_samples), batch_size=8, shuffle=False, collate_fn=collate)

    epochs = int(v_cfg["epochs"])
    grad_accum = int(v_cfg["grad_accum"])
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(v_cfg["lr"]), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and bool(v_cfg["fp16"])))

    best_acc = -1.0
    history = []
    save_dir = resolve_path("outputs/checkpoints/verifier")

    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        losses = []
        for step, batch in enumerate(loader):
            b = {k: {ik: iv.to(device) for ik, iv in v.items()} for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device == "cuda" and bool(v_cfg["fp16"]))):
                out = model.forward_train(
                    b["pos_pair"]["input_ids"],
                    b["pos_pair"]["attention_mask"],
                    b["neg_pair"]["input_ids"],
                    b["neg_pair"]["attention_mask"],
                    b["ev"]["input_ids"],
                    b["ev"]["attention_mask"],
                    b["pos_c"]["input_ids"],
                    b["pos_c"]["attention_mask"],
                    b["neg_c"]["input_ids"],
                    b["neg_c"]["attention_mask"],
                )
                loss = out["total"] / grad_accum
            scaler.scale(loss).backward()
            losses.append(float(out["total"].item()))
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        model.eval()
        correct, total, pos_s, neg_s = 0, 0, [], []
        with torch.no_grad():
            for batch in val_loader:
                b = {k: {ik: iv.to(device) for ik, iv in v.items()} for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=(device == "cuda" and bool(v_cfg["fp16"]))):
                    p_ent = torch.sigmoid(model.predict_entail_logits(b["pos_pair"]["input_ids"], b["pos_pair"]["attention_mask"])).float()
                    n_ent = torch.sigmoid(model.predict_entail_logits(b["neg_pair"]["input_ids"], b["neg_pair"]["attention_mask"])).float()
                    ev_e = model.encode_fact(b["ev"]["input_ids"], b["ev"]["attention_mask"]).float()
                    pc_e = model.encode_fact(b["pos_c"]["input_ids"], b["pos_c"]["attention_mask"]).float()
                    nc_e = model.encode_fact(b["neg_c"]["input_ids"], b["neg_c"]["attention_mask"]).float()
                p_sim = ((ev_e * pc_e).sum(dim=-1) + 1.0) / 2.0
                n_sim = ((ev_e * nc_e).sum(dim=-1) + 1.0) / 2.0
                p_comb = 0.65 * p_ent + 0.35 * p_sim
                n_comb = 0.65 * n_ent + 0.35 * n_sim
                pos_s.extend(p_comb.cpu().tolist())
                neg_s.extend(n_comb.cpu().tolist())
                correct += int((p_comb >= 0.5).sum().item() + (n_comb < 0.5).sum().item())
                total += int(p_comb.numel() * 2)

        val_acc = correct / max(1, total)
        rec = {
            "epoch": ep + 1,
            "train_loss": round(float(np.mean(losses)), 4),
            "val_acc": round(val_acc, 4),
            "val_pos_mean": round(float(np.mean(pos_s)), 4),
            "val_neg_mean": round(float(np.mean(neg_s)), 4),
        }
        history.append(rec)
        print(f"  [Verifier ep {ep+1}/{epochs}] {rec}")
        if val_acc >= best_acc:
            best_acc = val_acc
            model.save_checkpoint(save_dir, tokenizer)

    del model
    torch.cuda.empty_cache()
    return {"best_val_acc": round(best_acc, 4), "history": history, "checkpoint": str(save_dir)}


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph = GraphRepository.from_dir(resolve_path(cfg["project"]["data_dir"]))

    reranker_stats = train_reranker(cfg, graph, device=device)
    verifier_stats = train_verifier(cfg, device=device)

    out_path = resolve_path("outputs/train_reranker_verifier.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"device": device, "reranker": reranker_stats, "verifier": verifier_stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Train] Saved training summary to {out_path}")


if __name__ == "__main__":
    main()
