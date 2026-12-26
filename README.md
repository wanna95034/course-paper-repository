# KGQA-Hybrid：面向知识图谱多跳推理的混合路径搜索、小样本特征校准与对比式幻觉抑制系统

本项目为 2026 秋学期《人工智能》期末课程论文（主线 A · 方法型）的完整开源实现、实验复现工程与 FastAPI 前后端交互系统。

## 实时运行演示视频（DEMO）

- **演示视频路径（仓库根目录）**：[`KGQA-Hybrid_实时运行演示DEMO.mp4`](./KGQA-Hybrid_实时运行演示DEMO.mp4)（50 秒、1080p / 30fps、1:1 实时实录，未加速）
- **演示内容**：实时展示现代科研工作台全神经在线多跳问答（5 阶段流水线、证据重排滤噪、温度标定 NLI 逐句事实验证、交互式多跳搜索树）、一键左右分屏消融对照（Vanilla Dense RAG vs KGQA-Hybrid Full）以及 6 组完整实验看板与案例审计。

## 核心研究架构

针对开放学术知识图谱多跳推理中存在的**状态空间分支爆炸、GA 启发适应度饱和、长尾实体/路径小样本特征分布漂移、外部证据噪声干扰及大模型生成幻觉**五大痛点，构建五层协同闭环：

1. **模块① LLM 语义引导与双通道实体链接** (`src/kgqa_hybrid/planner/`)：将自然语言解析为受图谱白名单约束的 1–4 跳关系规划（禁止 LLM 越权直接作答），融合词法精确匹配与校准后语义向量检索。
2. **模块② 小样本特征分布校准层** (`src/kgqa_hybrid/calibration/`)：将轻量通道仿射校准（LFCU）、**符号保持型 Tukey 幂变换（Signed-Tukey）**、Top-$K$ 高频基类统计矩转移（DC）与 CORAL-lite 对齐正则迁移至双向语义嵌入空间，定量压缩分布漂移。
3. **模块③ 混合多跳搜索内核与非饱和 GA 优化** (`src/kgqa_hybrid/search/`, `src/kgqa_hybrid/ga/`)：统一实现 BFS、手工 A\*、原饱和 GA-A\*、**改进非饱和帕累托 GA-A\***、MCTS、Hybrid-A\* 与 Hybrid-MCTS 七种搜索内核，融合符号专家规则与路径价值分类器。
4. **模块④ 对比式证据检索与交叉重排滤噪** (`src/kgqa_hybrid/retrieval/`)：基于 `BAAI/bge-base-zh-v1.5` 与 `BAAI/bge-reranker-base`（Listwise InfoNCE + 边际排序 + 标定 BCE）过滤多跳关联论文中的噪声文档，并执行低置信度保守拒答门控。
5. **模块⑤ NLI 双头事实一致性校验与受约束自修正** (`src/kgqa_hybrid/verifier/`)：基于 `IDEA-CCNL/Erlangshen-Roberta-110M-NLI`（交叉蕴含头 + 事实对比投影头）对生成回答进行原子句切分与逐句核验，检出幻觉句并触发一致度增量门控（$\Delta > 0.03$）自修正。

---

## 快速开始（跨机可移植与缓存隔离）

### 1. 环境准备（严格要求 Python 3.11 64-bit + CUDA GPU）

> **重要提示（Python 架构与预训练权重）**：
> - 请务必使用 **64 位 Python 3.11**（如 `Python 3.11.x 64-bit`）；32 位解释器无法安装 64 位 SciPy 与 CUDA 版 PyTorch。
> - `outputs/checkpoints/` 目录已被 `.gitignore` 排除以避免大权重文件污染 Git 仓库。**全新克隆仓库（Clean Clone）**后：
>   - 若直接启动系统，模块④（重排器）与模块⑤（NLI 校验器）会自动回退至 HuggingFace 预训练底座（`BAAI/bge-reranker-base` 与 `IDEA-CCNL/Erlangshen-Roberta-110M-NLI`），系统可完整运行；
>   - 若需复现完整微调性能，请按下方步骤先执行 `scripts\run_calibration_exp.py`（生成 LFCU 校准权重）与 `scripts\train_reranker_verifier.py`（8GB GPU 约 3 分钟生成微调重排器与双头 NLI 校验器权重）。
> - `start.ps1` 与 `src/kgqa_hybrid/__init__.py` 均已做跨机兼容处理：仅当本机存在 `D:\deepseekWorkspace\aiLastExam\.ai_cache` 时才自动将缓存定向至该目录，否则遵循用户系统默认的 `HF_HOME` / `TORCH_HOME` 或 `.env` 配置。

```powershell
# 确认 64 位 Python 3.11
python -c "import sys, platform; print(sys.version, platform.architecture())"

# 创建独立虚拟环境
python -m venv .venv

# 安装 CUDA 版 PyTorch（适配 RTX 4070 / CUDA 12.x）
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu128

# 安装项目依赖
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. 配置环境变量与 API Key（可选）

复制 `.env.example` 为 `.env` 并填入 DeepSeek API Key（`.env` 已被 `.gitignore` 排除，绝不入库）：

```env
DEEPSEEK_API_KEY=sk-你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
HF_HOME=D:/deepseekWorkspace/aiLastExam/.ai_cache/huggingface
HF_ENDPOINT=https://hf-mirror.com
USE_HUB_KERNELS=NO
```

### 3. 一键启动 FastAPI 后台与 Web 前端

```powershell
.\start.ps1
# 或无 GPU / 轻量离线模式（仅启符号图谱与六内核搜索）：
.\start.ps1 -NoNeural
```

浏览器打开 <http://127.0.0.1:8000>，即可使用四大交互视图：
- **01 · 多跳推理与幻觉抑制工作台**（实时模块消融开关、搜索树可视化、重排滤噪、NLI 逐句核验；在线演示层额外挂载严格隔离的 28 篇经典 AI 基础论文证据包 `data/evidence/classic_ai_demo.jsonl`，默认仅在 FastAPI 演示模式启用 `include_demo_corpus=True`，与 3,000 篇离线评测基准完全隔离）
- **02 · 六内核多跳搜索对比**
- **03 · 小样本特征校准诊断**
- **04 · 全量实验看板与案例审计**

---

## 实验复现与测试命令

```powershell
# 环境与 GPU 自检
.\.venv\Scripts\python.exe scripts\check_env.py

# 单元测试与 FastAPI 离线契约测试
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe scripts\smoke_test.py

# 实验一：六内核多跳搜索 + 原饱和 GA vs 改进非饱和 GA（零 API 费用）
.\.venv\Scripts\python.exe scripts\run_search_ga_exp.py

# 实验二：小样本特征分布校准（LFCU + Signed-Tukey + Top-K DC）与漂移诊断（零 API 费用）
.\.venv\Scripts\python.exe scripts\run_calibration_exp.py

# 模块④⑤ 本地 8GB GPU 微调（对比重排器 + 双头 NLI 校验器，零 API 费用）
.\.venv\Scripts\python.exe scripts\train_reranker_verifier.py

# 实验三 & 四：对比重排与幻觉抑制 + 噪声/阈值敏感性扫描（需 DEEPSEEK_API_KEY，带断点缓存）
.\.venv\Scripts\python.exe scripts\run_rag_hallucination_exp.py

# 实验五：40 题端到端自由问答与人工核验表导出
.\.venv\Scripts\python.exe scripts\run_freeform_eval.py

# 实验五扩展：非 DeepSeek 异构独立裁判交叉一致性审计（Cohen's kappa，零 API 费用）
.\.venv\Scripts\python.exe scripts\run_cross_judge_audit.py

# 实验六：Dataset-D 跨图谱两跳引用 + 多文档综合 + 虚假前提/缺失条件复合评测（需 DEEPSEEK_API_KEY）
.\.venv\Scripts\python.exe scripts\run_composite_exp.py

# 生成全部 300-DPI 论文学术图（PNG + SVG）
.\.venv\Scripts\python.exe scripts\plot_all_figures.py

# 导出规范 Word (.docx) 与 PDF 论文（仓库已自带 paper/template_scau.docx 模版）
.\.venv\Scripts\python.exe paper\export_paper_docx.py --pdf
```

---

## 目录结构

- `KGQA-Hybrid_实时运行演示DEMO.mp4`：≤ 1 分钟 1:1 实时运行演示视频（1080p / 50 秒，位于仓库根目录）
- `data/`：自包含统一学术知识图谱（10,597 实体 / 57,597 三元组 / 3,000 论文证据 + 28 篇在线经典 AI 扩展包）与四大防泄露评测基准（Dataset-A / B / C / D）
- `src/kgqa_hybrid/`：五大核心算法模块与统一推理管道
- `backend/`：FastAPI 异步 REST 后台服务
- `frontend/`：零 CDN 独立交互式 Web 前端（HTML/CSS/JS + 本地 ECharts）
- `scripts/`：数据处理、实验复现、模型训练、学术出图与离线自检脚本
- `outputs/`：真实实验汇总 JSON、人工审计表与 300-DPI 论文高清图
- `paper/`：期末课程论文源稿、Word 导出脚本与 ≤ 1 分钟 DEMO 分镜脚本
