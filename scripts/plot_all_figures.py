"""Generate 300-DPI publication figures (PNG + SVG) from real experimental JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kgqa_hybrid.config import resolve_path  # noqa: E402


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig_dir = resolve_path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_architecture() -> None:
    """Figure 1: Overall 5-Module Hybrid KGQA Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.3, 2.8, 2.0, 1.7, "#eff6ff", "#1d4ed8", "① LLM 语义规划\n& 双通道链接", "自然语言 → 1~4跳关系\n实体词法 + 语义链接\n(严禁直接输出答案)"),
        (2.65, 2.8, 2.1, 1.7, "#f0fdf4", "#059669", "② 小样本特征校准", "LFCU 动态通道仿射\nSigned-Tukey 幂变换\nTop-K 基类统计矩转移"),
        (5.1, 2.8, 2.1, 1.7, "#fefce8", "#ca8a04", "③ 混合多跳搜索内核", "BFS/A*/MCTS/Hybrid\n非饱和帕累托 GA 优化\n符号规则 + 路径分类器"),
        (7.55, 2.8, 2.0, 1.7, "#fdf2f8", "#be185d", "④ 对比式重排滤噪", "BGE-zh 双编码检索\nBGE-reranker 难负重排\n阈值 τ 滤除噪声摘要"),
        (9.9, 2.8, 1.85, 1.7, "#fef2f2", "#dc2626", "⑤ NLI 校验与拒答", "Erlangshen 双头 NLI\n逐句核验与自修正\n低置信保守拒答门控"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.18, body, ha="center", va="bottom", fontsize=8.2, color="#1e293b", linespacing=1.45)

    for x0, x1 in [(2.32, 2.62), (4.77, 5.07), (7.22, 7.52), (9.57, 9.87)]:
        ax.annotate("", xy=(x1, 3.65), xytext=(x0, 3.65), arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))

    # Bottom layer: Unified KG & FastAPI Platform
    bottom_boxes = [
        (
            0.3,
            0.4,
            5.5,
            1.65,
            "#f8fafc",
            "#475569",
            "统一学术知识图谱与论文证据底座 (KG-Evidence-Unified)",
            "10,597 实体 · 57,597 三元组 · 12 类关系 · 3,000 篇论文证据\n"
            "Dataset-A(多跳700题) · Dataset-B(含噪/不可答1,100题)\n"
            "Dataset-C(端到端自由问答40题，严格实体/论文ID防泄露)",
        ),
        (
            6.15,
            0.4,
            5.6,
            1.65,
            "#eef2ff",
            "#4338ca",
            "FastAPI 后台 + 轻量交互式 Web 前端（四视图实时消融）",
            "REST API (/api/qa/ask, /api/search/compare, /api/calibration)\n"
            "交互式搜索树 · 实时模块消融开关 · 分布漂移 PCA 诊断\n"
            "对比重排滤噪卡片 · NLI 逐句核验与幻觉自修正 Diff 面板",
        ),
    ]
    for x, y, w, h, fc, ec, title, body in bottom_boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.16, body, ha="center", va="bottom", fontsize=7.9, color="#334155", linespacing=1.45)

    ax.annotate("", xy=(3.05, 2.72), xytext=(3.05, 2.08), arrowprops=dict(arrowstyle="<->", lw=1.6, color="#64748b", ls="--"))
    ax.annotate("", xy=(8.95, 2.72), xytext=(8.95, 2.08), arrowprops=dict(arrowstyle="<->", lw=1.6, color="#64748b", ls="--"))
    ax.set_title("图 1  面向知识图谱多跳推理的混合搜索、特征校准与幻觉抑制总体架构", fontsize=12.5, fontweight="bold", pad=6)
    save_fig(fig, "fig1_architecture")


def plot_fig2_search_ga() -> None:
    p = resolve_path("outputs/exp1_search_ga.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    b100 = data["test_by_budget"]["100"]
    engines = list(b100.keys())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Multi-budget accuracy curves
    budgets = [int(b) for b in data["test_by_budget"].keys()]
    for ename in ["BFS", "Manual-A*", "Legacy-GA-A*", "Improved-GA-A*", "MCTS", "Hybrid-A*"]:
        if ename not in b100:
            continue
        ys = [data["test_by_budget"][str(b)][ename]["accuracy_mean"] * 100 for b in budgets]
        axes[0].plot(budgets, ys, marker="o", linewidth=2.1, label=ename)
    axes[0].set_title("(a) 多预算下各搜索内核测试集准确率对比", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("节点扩展预算 (Budget)")
    axes[0].set_ylabel("准确率 (%)")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Right: Dual-axis bar + line showing Mean Expanded Nodes vs Answer Coverage (%) @ B=100
    x = np.arange(len(engines))
    exps = [b100[e]["mean_expanded"] for e in engines]
    covs = [b100[e]["answer_coverage"] * 100 for e in engines]
    bars = axes[1].bar(x, exps, width=0.52, color="#2563eb", alpha=0.88, label="平均扩展节点（越低越优）")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(engines, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("平均扩展节点数", color="#1d4ed8")
    axes[1].set_ylim(0, max(exps) * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    ax2 = axes[1].twinx()
    ax2.plot(x, covs, color="#059669", marker="D", linewidth=2.2, label="终点答案覆盖率 (%)")
    for xi, cv in zip(x, covs):
        ax2.text(xi, cv + 2.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#047857")
    ax2.set_ylabel("答案覆盖率 (%)", color="#059669")
    ax2.set_ylim(45, 108)
    axes[1].set_title("(b) 扩展效率与答案覆盖率权衡 (Budget=100)", fontsize=11, fontweight="bold")

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper center", fontsize=8.2, frameon=True)

    fig.suptitle("图 2  实验一：六内核多跳搜索与改进非饱和 GA 性能对比", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig2_search_ga_pareto")


def plot_fig3_calibration() -> None:
    p = resolve_path("outputs/exp2_calibration.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # (a) 1-shot & 5-shot episodic ablation
    abl = data["episodic_ablation"]
    labels = ["Raw\nBGE", "ReLU-\nTukey", "Signed-\nTukey", "+Top-K\nDC", "LFCU+\nCORAL", "Full\nDual"]
    keys = list(abl.keys())
    x = np.arange(len(keys))
    w = 0.36
    y1 = [abl[k]["1_shot_acc"] * 100 for k in keys]
    y5 = [abl[k]["5_shot_acc"] * 100 for k in keys]
    axes[0].bar(x - w / 2, y1, width=w, label="1-shot", color="#2563eb")
    axes[0].bar(x + w / 2, y5, width=w, label="5-shot", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels[: len(keys)], fontsize=8.2)
    axes[0].set_ylabel("准确率 (%)")
    axes[0].set_ylim(0, 95)
    axes[0].set_title("(a) 小样本特征校准模块消融", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="upper left", ncol=2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # (b) Raw PCA scatter
    raw_xy = np.array(data["pca_visualization"]["raw_xy"])
    cal_xy = np.array(data["pca_visualization"]["cal_xy"])
    vis_labels = data["pca_visualization"]["labels"]
    uniq = sorted(set(vis_labels))
    cmap = plt.cm.tab10(np.linspace(0, 1, max(2, len(uniq))))
    for idx, cname in enumerate(uniq):
        mask = np.array([l == cname for l in vis_labels])
        axes[1].scatter(raw_xy[mask, 0], raw_xy[mask, 1], s=14, alpha=0.75, color=cmap[idx], label=cname.replace("paper_", "").replace("ent_", ""))
        axes[2].scatter(cal_xy[mask, 0], cal_xy[mask, 1], s=14, alpha=0.75, color=cmap[idx])

    dr = data["drift_diagnostics"]
    axes[1].set_title(f"(b) 校准前分布 (base_dist={dr['raw']['base_dist_l2']})", fontsize=10.5, fontweight="bold")
    axes[2].set_title(f"(c) 校准后分布 (base_dist={dr['calibrated']['base_dist_l2']}, -{dr['base_dist_reduction_pct']}%)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("图 3  实验二：小样本特征分布校准消融与漂移诊断可视化", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_calibration_drift")


def plot_fig4_hallucination() -> None:
    p = resolve_path("outputs/exp3_4_hallucination.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    e3 = data["exp3_main_comparison"]
    names = list(e3.keys())
    short = ["Native\nLLM", "Vanilla\nRAG", "KG+\nDirect", "KG+Calib+\nReranker", "KGQA-Hybrid\nFull"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(names))
    w = 0.25
    acc = [e3[n]["overall_accuracy"] * 100 for n in names]
    hal = [e3[n]["hallucination_rate"] * 100 for n in names]
    abst = [e3[n]["abstention_accuracy"] * 100 for n in names]

    b1 = ax.bar(x - w, acc, width=w, label="综合准确率 (%)", color="#1d4ed8")
    b2 = ax.bar(x, hal, width=w, label="幻觉率 (% ↓)", color="#dc2626")
    b3 = ax.bar(x + w, abst, width=w, label="不可答正确拒答率 (%)", color="#059669")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(short[: len(names)], fontsize=9.5)
    ax.set_ylim(0, 120)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("图 4  实验三：30% 噪声干扰下五种框架准确率、幻觉率与拒答率对比", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "fig4_hallucination_comparison")


def plot_fig5_sensitivity() -> None:
    p = resolve_path("outputs/exp3_4_hallucination.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    ns = data["exp4_noise_sweep"]
    ts = data["exp4_threshold_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # (a) Noise robustness
    n_labels = list(ns.keys())
    m_names = list(ns[n_labels[0]].keys())
    for mn in m_names:
        accs = [ns[nl][mn]["overall_accuracy"] * 100 for nl in n_labels]
        axes[0].plot(n_labels, accs, marker="s", linewidth=2.2, label=mn)
    axes[0].set_title("(a) 不同噪声比例下综合准确率退化趋势", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("干扰噪声文档比例")
    axes[0].set_ylabel("综合准确率 (%)")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.2)

    # (b) Threshold sweep
    taus = list(ts.keys())
    axes[1].plot(taus, [ts[t]["overall_accuracy"] * 100 for t in taus], marker="o", lw=2.2, color="#1d4ed8", label="综合准确率 (%)")
    axes[1].plot(taus, [ts[t]["hallucination_rate"] * 100 for t in taus], marker="^", lw=2.2, color="#dc2626", label="幻觉率 (%)")
    axes[1].plot(taus, [ts[t]["abstention_accuracy"] * 100 for t in taus], marker="D", lw=2.2, color="#059669", label="不可答拒答率 (%)")
    axes[1].set_title("(b) 保守拒答阈值 τ 敏感性权衡曲线 (30% 噪声)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("重排拒答阈值 τ_reject")
    axes[1].set_ylabel("百分比 (%)")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("图 5  实验四：噪声鲁棒性与阈值敏感性分析", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig5_noise_threshold_sensitivity")


def plot_fig6_freeform() -> None:
    p = resolve_path("outputs/exp5_freeform.json")
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    by_cat = data["by_category"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # (a) 40-question freeform breakdown
    cat_map = {
        "multi_hop_kg": "多跳图谱问答\n(20题)",
        "evidence_rag": "含噪证据问答\n(10题)",
        "unanswerable_evidence": "不可答摘要题\n(5题)",
        "out_of_graph_trap": "图外虚构陷阱\n(5题)",
    }
    cats = [c for c in cat_map if c in by_cat]
    labels = [cat_map[c] for c in cats]
    vals = [by_cat[c]["pass_rate"] * 100 for c in cats]
    colors = ["#1d4ed8", "#2563eb", "#059669", "#10b981"]
    bars = axes[0].bar(np.arange(len(cats)), vals, width=0.52, color=colors)
    for b, c in zip(bars, cats):
        h = b.get_height()
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%\n({by_cat[c]['passed']}/{by_cat[c]['total']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].set_xticks(np.arange(len(cats)))
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("端到端通过 / 正确拒答率 (%)")
    axes[0].set_title(f"(a) 实验五：40 题自由问答分类通过率 (总计 {data['overall_pass_rate']*100:.1f}%)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # (b) Training convergence of Dual-Head NLI Verifier (Module 5)
    t_path = resolve_path("outputs/train_reranker_verifier.json")
    if t_path.exists():
        t_data = json.loads(t_path.read_text(encoding="utf-8"))
        vh = t_data["verifier"]["history"]
        eps = [r["epoch"] for r in vh]
        axes[1].plot(eps, [r["val_acc"] * 100 for r in vh], marker="o", lw=2.4, color="#1d4ed8", label="验证集准确率 (%)")
        axes[1].plot(eps, [r["val_pos_mean"] * 100 for r in vh], marker="s", lw=2.0, color="#059669", label="忠实句得分均值 (%)")
        axes[1].plot(eps, [r["val_neg_mean"] * 100 for r in vh], marker="^", lw=2.0, color="#dc2626", label="幻觉句得分均值 (%)")
        axes[1].set_xticks(eps)
        axes[1].set_xlabel("微调轮次 (Epoch)")
        axes[1].set_ylabel("百分比 (%)")
        axes[1].set_ylim(10, 108)
        axes[1].set_title("(b) 模块⑤ 双头 NLI 事实校验器收敛与正负间隔演进", fontsize=10.5, fontweight="bold")
        axes[1].legend(fontsize=8.5, loc="center right")
        axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("图 6  实验五：端到端自由问答评测与双头事实校验器收敛分析", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig6_freeform_and_verifier")


def main() -> None:
    plot_fig1_architecture()
    plot_fig2_search_ga()
    plot_fig3_calibration()
    plot_fig4_hallucination()
    plot_fig5_sensitivity()
    plot_fig6_freeform()
    print("[Plot] Generated available figures in outputs/figures/")


if __name__ == "__main__":
    main()
