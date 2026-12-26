# 面向知识图谱多跳推理的混合路径搜索、小样本特征校准与对比式幻觉抑制研究

<center>[学生姓名]，王美华（通讯作者，wangmeihua@scau.edu.cn）</center>
<center>华南农业大学数学与信息学院（软件学院），广州 510642</center>

## 摘 要

面向开放学术知识图谱的多跳推理与知识问答是人工智能从封闭规则走向真实复杂应用的关键任务。然而，在实际部署中，单一范式普遍面临四重瓶颈：其一，盲目搜索与手工启发式在开放干扰关系和高跳数图谱中极易遭遇状态空间分支爆炸，而传统遗传算法（GA）若在步数惩罚项引入硬截断饱和，进化将丧失选择梯度；其二，将大语言模型（LLM）直接用于高频搜索树节点打分延迟高昂且缺乏排序区分度，而如何在不依赖预言机关系白名单的开放图谱上兼顾搜索效率与多答案完备性仍具挑战；其三，在知识图谱长尾实体与小样本语义类别上，预训练双编码器表征存在类间可分性不足与流形漂移，直接迁移视觉领域的单边 ReLU-Tukey 变换又会破坏双向 Transformer 嵌入的负半轴几何；其四，当多跳检索结果混入高相似度的强干扰噪声文档或面对图外不可答陷阱时，原生 LLM 极易编造看似合理却违背事实的严重幻觉。

针对上述问题，本文提出并实现了一套**“混合多跳路径搜索 + 几何保持型小样本特征校准 + 对比式证据重排与双头 NLI 事实校验”**统一框架（KGQA-Hybrid），并落地为基于 FastAPI 与零 CDN 交互前端的实时消融平台。核心方法包括：（1）将 LLM 精准定位于前端结构化查询规划与后端证据受限综合，并在状态空间搜索层提出**平滑非饱和帕累托 GA 适应度函数**，融合符号软硬规则与 13 维非预言机结构路径价值分类器构建 Hybrid-A\* / Hybrid-MCTS 搜索内核；（2）将小样本特征分布校准迁移至双向语义嵌入空间，提出**有界残差通道仿射单元（LFCU）+ 恒等锚点 CORAL-lite 正则 + 双向 Signed-Tukey 幂变换 + Top-$K$ 基类统计矩转移与收缩协方差高斯采样（DC）**；（3）基于严格零泄露难负样本微调的 `bge-reranker-base` 对比重排器与 `Erlangshen-Roberta-110M-NLI` 双头事实校验器构建三层幻觉防线、双阶段保守拒答门控与增益门控自修正闭环。

在自包含统一学术知识图谱 `KG-Evidence-Unified`（10,597 实体、57,597 三元组、3,000 篇论文逐字证据）及四大严格防泄露基准上的实证结果表明：（1）在移除单步前瞻且放开中间跳干扰关系的开放压力测试（Budget=100）中，改进非饱和 GA 将平均扩展节点数较原饱和 GA 压缩 **48.7%**（`7.88 → 4.04`），Hybrid-A\* 进一步压降至 **`3.80`**（Hits@1 `95.68%`、冗余率 `2.52%`），Hybrid-MCTS 则取得最高 Hits@1 **`97.12 ± 1.69%`** 与多答案 Macro-F1 **`0.7779`**（扩展节点较原生 MCTS 压缩 **23.6%**、冗余率降低 **40.4%**）；（2）在剥离全部类标签字符串、排除测试集论文的 **36 类不相交（19 基类 / 17 新类）** 5-way 小样本基准上，双阶段校准将 1-shot 准确率由 Raw BGE 的 `57.32%` 提升至 **`66.00%`**（配对增益 $\Delta = +8.68\%$，Wilcoxon $p = 2.71\times 10^{-27}$），5-shot 由 `76.36%` 提升至 **`78.76%`**（高斯协方差 DC，$p = 6.43\times 10^{-9}$），同时尺度不变 Fisher 判别比提升 **+38.6%**；（3）在无预言机注入、顶部注入 30% 强干扰噪声的 Dataset-B 八框架对比中，KGQA-Hybrid Full 将 R@1/R@3 提升至 **`100.0%`**、噪声滤除率跃升至 **`100.0%`**、幻觉率由原生 LLM 的 **`41.0%`** 压降至 **`1.0%`**（准确率 **`90.0%`**，超越 Vanilla Dense RAG `85.0%`、CRAG 三态纠正 `85.0%` 与 BM25+零样本重排 `89.0%`）；经五类难负样本微调与验证集后处理温度标定（$T=1.15, \tau=0.445$）的双头 NLI 校验器在 151 条真实 LLM 输出上取得 **ROC-AUC `0.778` / Balanced Acc `71.4%`**（全面超越零样本 NLI `0.750 / 68.8%`），并在高幻觉流等算力对照中以 **`72.0%`** 准确率（救回 **16 条**真实幻觉）显著击败等算力盲目自修正（`44.0%`）；（4）在 40 题自由问答（Dataset-C）中取得 **`95.0%`** 通过率与 **`100.0%`** 拒答 F1（相对 Vanilla Dense RAG `42.5%` 提升 +52.5 pp，非 DeepSeek 异构独立裁判交叉一致性 **Cohen's $\kappa = 0.8885$**）；在新增 25 题**跨图谱两跳引用 + 多文档综合 + 虚假前提/缺失条件复合基准（Dataset-D）**上取得 **`100.0%`** 综合准确率与 **`100.0%`** 噪声滤除率，大幅超越 KG-Only（`80.0%`）与 Vanilla Dense RAG（`40.0%`）。

**关键字**：知识图谱多跳推理；A\*/MCTS 混合搜索；非饱和遗传算法；小样本特征分布校准；对比式检索重排；事实一致性校验；幻觉抑制

---

## 一、背景与目标

随着人工智能技术从封闭实验室基准走向真实开放产业场景，决定系统能否可信落地的核心瓶颈不再仅仅是单点基准精度，而是系统在**知识不完备、长尾小样本漂移与多源强干扰噪声**并存条件下，能否输出**推理路径可解释、特征表征抗漂移、生成结论无幻觉且知之为知之（证据不足时主动拒答）**的可验证决策。回顾人工智能推理与可信表征技术的演进，五个阶段的核心挑战天然构成一条紧密耦合的递进主线：

1. **早期规则与单跳图检索的过度作答隐患**：传统专家规则系统在封闭规则集内具备极高可靠性，但在规则覆盖之外难以泛化；而单跳图关系检索与知识图谱嵌入在面对残缺或无解输入时，往往因缺乏保守拒答（Abstention）门控而强行返回候选结论，暴露出早期“结构化幻觉”问题。
2. **一阶逻辑与不确定性弃权的规模瓶颈**：引入一阶谓词逻辑、贝叶斯网络与 D-S 证据理论并配合决策级弃权门控能够显著压低误答率，但依赖人工编写的规则库难以扩展至万级实体、多跳关系的开放知识网络。
3. **知识图谱多跳搜索的分支爆炸与规划—检索协同挑战**：将 2–4 跳复杂问答建模为状态空间搜索后，经典盲目搜索（BFS）与手工启发式 A\* [1] 在开放干扰关系与高扇出节点上扩展急剧膨胀；近期大模型图谱推理工作如 Think-on-Graph（ToG）[6] 依赖 LLM 逐跳迭代打分，在 2–4 跳问题上平均需要 11–14 次 LLM 调用且延迟高昂；而 Reasoning on Graphs（RoG）[7]、G-Retriever [8] 与 SubgraphRAG [9] 进一步表明，将“轻量化图结构搜索/子图检索”与“LLM 语义规划及受限推理”解耦可显著兼顾效率与忠实度。与此同时，采用遗传算法（GA）自动优化启发权重时，若适应度函数中的步数惩罚存在硬截断饱和区（如 $\min(1, \bar{S}/4)$），进化过程会丧失选择梯度而陷入次优平台。
4. **长尾实体与小样本语义类别的特征分布漂移**：在开放学术图谱的稀缺关系模式与长尾研究主题上，每类仅含 1–5 个标注样本，预训练中文双编码器（如 BGE [5]）的语义向量存在类间边界模糊与原型方差过大的问题。计算机视觉领域的分布校准方法（Distribution Calibration, DC）[3] 通过 Tukey 幂变换与 Top-$K$ 基类统计矩及高斯协方差采样显著提升了 1-shot 性能，但直接将其单边 ReLU-Tukey 变换套用到双向 Transformer 语义向量时会截断负半轴几何，无约束微调校准头又极易在少量基类上过拟合坍缩。
5. **检索增强生成（RAG）中的强干扰噪声与事实幻觉**：标准 RAG [4] 将外部文本片段引入 LLM 上下文，但 Cuconasu 等人 [12] 在 SIGIR 2024 指出，与问题实体高度相关的“强干扰噪声文档（Hard Distractors）”会令 RAG 准确率骤降 14–19 个百分点。虽然 Self-RAG [10] 与 CRAG [11] 探索了检索自省与纠正机制，FActScore [13] 与 MiniCheck [14] 推进了原子陈述级事实核验，Kamoi 等人 [15] 与 AbstentionBench [16] 却警示：纯内在自我修正往往无效，且大模型在不可答问题上的拒答校准极具挑战。

围绕上述贯穿性科学问题，本文拒绝多模块简单堆砌，构建了一套“**符号路径搜索—神经特征校准—对比检索滤噪—事实核验拒答**”协同闭环框架（KGQA-Hybrid），明确三大研究目标：

1. **构建抗干扰、可解释的混合多跳路径搜索架构**：统一实现 BFS、手工 A\* [1]、原饱和 GA-A\*、改进非饱和帕累托 GA-A\*、MCTS [2]、Hybrid-A\* 与 Hybrid-MCTS 七套搜索内核，提出**对数平滑非饱和帕累托 GA 适应度函数**攻克截断饱和缺陷，并在无单步前瞻与开放干扰关系的压力测试中验证路径分类器与软硬规则的真实增益。
2. **突破跨模态小样本特征分布校准的几何失配与统计显著性验证**：提出面向双向语义空间的**有界残差 LFCU + 恒等锚点 CORAL-lite 正则 + Signed-Tukey 幂变换 + Top-$K$ 基类矩转移与收缩协方差高斯采样（DC）[3]**，在严格去标签泄露、零测试集污染的 36 类不相交基准上通过配对 Bootstrap 与 Wilcoxon 检验验证统计显著性，并如实报告分布漂移与偏度指标。
3. **建立端到端对比式滤噪重排与双头 NLI 幻觉抑制闭环系统**：基于严格按划分隔离难负样本微调 `bge-reranker-base` [5] 与 `Erlangshen-Roberta-110M-NLI` [17]，建立零样本/微调重排对照、真实 LLM 幻觉核验评测与双阶段保守拒答门控，并落地为支持实时模块消融开关的 FastAPI 后台与零 CDN 四视图交互式 Web 平台 [18]。

---

## 二、相关技术与工具准备

### 2.1 编程语言、可移植性与硬件环境

本系统全部代码基于 **Python 3.11.17（64 位）** 开发（32 位解释器无法安装 64 位 SciPy 与 CUDA PyTorch）。为兼顾本机 D 盘隔离与 GitHub 跨机克隆可移植性，入口包 `src/kgqa_hybrid/__init__.py` 与启动脚本 `start.ps1` 均采用条件缓存探测机制：仅当目标缓存根目录存在时自动配置 `HF_HOME` 与 `TORCH_HOME`，否则遵循用户系统默认缓存路径；同时仓库中通过 `.gitignore` 排除大体积模型权重目录 `outputs/checkpoints/`，全新克隆后系统支持自动回退至 HuggingFace 预训练底座运行，或运行 `scripts/train_reranker_verifier.py` 一键复现微调权重 [18]。本地深度训练与推理均基于 **NVIDIA GeForce RTX 4070 Laptop GPU（8 GB VRAM，CUDA 12.8）**，全面启用 `torch.amp` FP16 自动混合精度与梯度检查点。

### 2.2 核心软件与前后端框架

- **深度学习与科学计算**：`PyTorch 2.11.0+cu128`、`Transformers 5.27.1`、`Accelerate`、`Scikit-learn 1.9.1`、`NumPy 2.4.6`、`SciPy 1.17.1`。
- **前后端交互系统**：后台采用 **FastAPI 0.168.4 + Uvicorn 0.58.0 + Pydantic 2.14.4**，提供生命周期模型预加载、6 组 `/api/*` 业务 REST 接口与 1 个 `/` 前端入口路由；前端采用原生 **HTML5 / CSS3 / JavaScript + 本地离线 ECharts 5**（零 CDN、零 Node 构建依赖），支持交互式力导向搜索树、实时消融开关与全量实验看板。
- **大模型接口与复现保障**：通过 `openai` SDK 调用 DeepSeek（`deepseek-chat`），并自主实现基于 SHA-256 提示哈希的 JSONL 磁盘缓存客户端（`CachedLLMClient`）与指数退避重试机制，确保实验零重复扣费与完全可复现。

### 2.3 五大核心算法组件

1. **模块① LLM 查询规划与双通道实体链接（`kgqa_hybrid.planner`）**：借鉴 RoG [7] 的规划—检索解耦范式，采用受图谱动态关系与实体类型白名单约束的 Pydantic JSON 规划器（严禁 LLM 越权直接作答），配合规范化词法倒排索引与校准语义向量双通道实体链接。
2. **模块② 双阶段小样本特征分布校准（`kgqa_hybrid.calibration`）**：包含有界残差通道仿射单元 `LearnableFeatureCalibrationUnit`、双向符号保持变换 `signed_tukey_transform`、`DistributionCalibrator`（同时支持 Top-$K$ 原型矩转移与 Yang 等人 [3] 风格的收缩协方差高斯虚拟采样分类）以及联合恒等锚点正则的 `AlignedCalibrationLoss`。
3. **模块③ 多跳状态空间搜索与遗传优化（`kgqa_hybrid.search`, `kgqa_hybrid.ga`）**：包含可切换标准约束/开放压力模式的 `SearchProblem`、5 维图结构启发特征提取器、基于 13 维非预言机结构特征的类别平衡路径价值分类器 `PathValueClassifier`、7 套统一契约搜索引擎及饱和/非饱和双模式 GA 优化器。
4. **模块④ 对比式语义检索与交叉重排（`kgqa_hybrid.retrieval`）**：以中文语义双编码器 `BAAI/bge-base-zh-v1.5`（102M）[5] 联合 Stage 1–3 图谱实体链接召回候选文档，以 `BAAI/bge-reranker-base`（278M）[5] 联合 Listwise InfoNCE、概率边际排序与标签平滑 BCE 损失微调，实现标题遮蔽语义理解与强干扰噪声过滤。
5. **模块⑤ 双头 NLI 事实一致性校验与自修正（`kgqa_hybrid.verifier`）**：以中文 NLI 底座 `IDEA-CCNL/Erlangshen-Roberta-110M-NLI`（110M）[17] 构建交叉蕴含头 + 256 维事实对比投影双头网络，借鉴 FActScore [13] 与 MiniCheck [14] 思路对回答进行原子句切分与逐句核验，并结合首句/实质内容感知的精准拒答判定与增益门控自修正。

### 2.4 统一学术图谱与三大严格防泄露评测基准

为确保代码仓库轻量自包含（数据总容量 < 10 MB）且严格杜绝训练/验证/测试跨集合泄露，本文基于 OpenAlex 开放学术知识图谱与 3,000 篇论文的真实逐字摘要证据句，构建了统一底座 **`KG-Evidence-Unified`**（**10,597 个实体、57,597 条三元组、12 类语义关系、10 类实体类型、3,000 篇论文证据文档**），并按实体/论文 ID 严格隔离划分三大评测基准（表 1）：

| 基准名称 | 规模与划分（Train / Val / Test） | 任务形态与评测协议 | 防泄露与去偏约束 |
| :--- | :---: | :--- | :--- |
| **Dataset-A**（多跳与小样本集） | 多跳 700 题（420 / 141 / 139）；小样本 **36 类**（19 基类 / 17 新类） | 2/3/4 跳（200/300/200）搜索，同步评测**标准约束**与**开放干扰关系压力测试**；小样本构成 $C(17,5)=6{,}188$ 个独立 5-way 任务 | 验证集专用于 GA 寻优；小样本彻底剥离全部类标签词并排除全部 250 篇 Dataset-B 测试论文 |
| **Dataset-B**（含噪与不可答集） | 全量 1,100 题（Train 600+100 / Val 120+30 / Test 200+50） | 覆盖任务/贡献/架构/数据集/指标/对比/局限等 10 类论文问答；实验三从 250 道测试题中分层抽取固定 **100 题**（80 可答 + 20 不可答），实验四扫描固定 **50 题**（40+10） | 按 `paper_id` 严格划分（训练/验证负样本 0 泄露至测试集）；不可答目标论文绝不入库；采用顶部强干扰噪声注入 |
| **Dataset-C**（端到端自由问答集） | 40 题（20 多跳 + 10 含噪证据 + 5 不可答 + 5 图外陷阱） | 完整自然语言端到端评测（对照 Vanilla Dense RAG 基线），并增设非 DeepSeek 异构独立裁判交叉复核计算 Cohen's $\kappa$ | 25 题为独立构造自由问答；15 篇论文题抽自未参与重排/校验训练的 `dataset_b/test.jsonl`（0 训练泄露），并已透明披露 |
| **Dataset-D**（跨图跨文复合集） | 25 题（15 两跳引用多文档综合 + 5 虚假前提 + 5 缺失条件陷阱） | 强制单题同时调用全部五大模块（链接→两跳引用搜索→30% 高噪多文档子查询重排→跨文档综合→NLI 核验/拒答） | 全部两跳引用链采自真实 `KG-Evidence-Unified` 拓扑，覆盖 AbstentionBench [16] 风格的虚假前提与跨文档缺失条件难题 |

---

## 三、算法设计与系统实现

### 3.1 总体架构与问题形式化

给定学术知识图谱 $\mathcal{G}=(\mathcal{V},\mathcal{R},\mathcal{E})$、论文文本证据库 $\mathcal{D}$ 与用户自然语言问题 $q$，本系统（图 1）将端到端推理建模为五阶段协同决策闭环：首先由前端规划器将 $q$ 映射为受白名单约束的结构化计划 $\pi=(v_0, [r_1,\dots,r_L], \tau_{\text{ans}}, m)$；随后经双通道链接与小样本特征分布校准锁定起点实体；接着在状态空间中运行混合多跳搜索引擎定位最优证据路径 $P^*$；然后将真实图谱检索到的关联论文与稠密检索候选文档送入对比交叉重排器滤除强干扰噪声并执行第一道保守拒答门控；最后由 LLM 在严格证据约束下综合回答，并交由双头 NLI 分支逐句核验事实一致性与执行增益门控自修正。

![图 1  面向知识图谱多跳推理的混合搜索、特征校准与幻觉抑制总体架构](../outputs/figures/fig1_architecture.png)

### 3.2 混合多跳搜索内核与非饱和帕累托 GA 优化

#### 1. 状态空间建模、开放压力设定与冗余率定义
将多跳问答形式化为状态空间搜索问题：状态 $s=(v, d, P_v, P_r)$ 表示当前位于实体 $v\in\mathcal{V}$、深度为 $d$、已走节点 $P_v$ 与关系序列 $P_r$。在**标准约束模式**下，`SearchProblem.expand(s)` 施加无环约束、末跳类型约束与单步前瞻死路剪枝。然而，若全部中间跳均由完美关系白名单和单步前瞻保护，局部图谱退化为无死路问题，无法区分路径价值分类器与软规则的真实贡献。为此，本文进一步引入更贴近真实开放检索的**开放干扰关系压力模式（Stress Noisy-Open Test）**：禁用单步死路前瞻，并放开所有中间跳遍历图谱真实全部出边关系（保留真实死路与大量干扰分支），仅在末跳保留目标关系与实体类型约束。此外，为修正将重复边数除以扩展节点数导致冗余率超过 100% 的度量缺陷，本文将冗余扩展占比严格定义为重复生成状态数占总生成状态数之比：

$$R_{\text{red}} = \frac{N_{\text{dup}}}{\max(1, N_{\text{gen}})} \in [0, 1]$$

在此基础上，提取 5 维归一化至 $[0,1]$ 的图结构启发特征 $\boldsymbol{\phi}(s)=[\phi_{\text{rem}}, \phi_{\text{cand}}, \phi_{\text{out}}, \phi_{\text{in}}, \phi_{\text{rare}}]^\top$，并另构造 13 维不含任何预言机信息的局部拓扑与度分布特征训练类别平衡逻辑回归路径价值分类器 $p_{\text{clf}}(s)$，配合对超高度枢纽节点的符号软规则阻尼 $r_{\text{soft}}(s)\in[0,1]$。

#### 2. 混合评估函数与非饱和帕累托 GA 适应度改进
Hybrid-A\* 综合优先代价函数融合参数化启发式、路径价值分类器与符号软规则：

$$f_{\text{hybrid}}(s) = d + w_h \cdot (\boldsymbol{\theta}^\top \boldsymbol{\phi}(s)) + w_{\text{clf}} \cdot \big(1 - p_{\text{clf}}(s)\big) + w_{\text{rule}} \cdot r_{\text{soft}}(s)$$

经典线性截断适应度 $F_{\text{legacy}}(\boldsymbol{\theta}) = \text{Acc}_{\text{val}} - 0.2 \cdot \min(1, \bar{S}/4)$ 在平均搜索步数 $\bar{S} \ge 4$ 时会恒饱和于惩罚上限 $0.2$，使扩展 9.8 个节点的劣质个体与扩展 4.0 个节点的优质个体获得完全相同的适应度而无法被淘汰。为此，本文提出**对数平滑非饱和帕累托适应度函数**：

$$F_{\text{pareto}}(\boldsymbol{\theta}) = \text{Acc}_{\text{val}}(\boldsymbol{\theta}) - w_{\text{exp}} \cdot \frac{\ln(1 + \bar{E}(\boldsymbol{\theta}))}{\ln(1 + B)} - w_{\text{red}} \cdot \bar{R}_{\text{red}}(\boldsymbol{\theta})$$

其中 $\bar{E}(\boldsymbol{\theta})$ 为平均扩展节点数，$B=100$ 为扩展预算上限，$\bar{R}_{\text{red}}(\boldsymbol{\theta})$ 为有界平均冗余占比（$w_{\text{exp}}=0.22, w_{\text{red}}=0.08$）。对数归一化项在 $[0, B]$ 区间严格单调递增且处处存在有效梯度，持续驱动遗传算法压缩开放分支扩展代价。Hybrid-MCTS 则采用 PUCT 风格探索策略 [2]，将混合先验概率注入树策略以兼顾搜索效率与多答案 Macro-F1。

### 3.3 面向双向语义空间的几何保持型小样本特征分布校准

将计算机视觉领域的分布校准 [3] 迁移至双向中文 Transformer 语义空间（`bge-base-zh-v1.5` [5]）面临两处本质挑战：（1）传统 `ReLU-Tukey` 直接清零负半轴，破坏双向语义方向几何；（2）在基类有限时，无约束通道仿射层极易过拟合基类分类边界而导致未见新类流形坍缩。本文提出双阶段几何保持校准方法，并在 `configs/default.yaml` 与训练代码中完全对齐超参数：

1. **阶段一（训练期）：有界残差 LFCU + 恒等锚点 CORAL-lite 损失**
   将通道缩放与平移约束在有界区间 $\delta=0.12$ 内，并零初始化末端投影层以从预训练流形精确恒等起步：
   $$\tilde{\mathbf{z}} = \big(1 + \delta\tanh(\boldsymbol{\gamma}(\mathbf{z}))\big) \odot \mathbf{z} + \delta\tanh(\boldsymbol{\beta}(\mathbf{z}))$$
   训练目标联合余弦温度交叉熵（$\tau=12.0$）、同类 Support/Query 一二阶矩对齐（CORAL-lite，$\lambda_{\text{align}}=0.15, \beta_{\text{var}}=0.5$）与**恒等几何锚点正则**（$\lambda_{\text{id}}=1.2$）：
   $$\mathcal{L}_{\text{cal}} = \mathcal{L}_{\text{CE}}^{\text{cos}}(\tau) + \lambda_{\text{align}}\frac{1}{N}\sum_{c=1}^{N}\Big(\|\boldsymbol{\mu}_c^S-\boldsymbol{\mu}_c^Q\|_2^2 + \beta_{\text{var}}\|\boldsymbol{\sigma}_c^S-\boldsymbol{\sigma}_c^Q\|_2^2\Big) + \lambda_{\text{id}}\|\tilde{\mathbf{z}}-\mathbf{z}\|_2^2$$
2. **阶段二（推理期）：双向 Signed-Tukey + Top-$K$ 矩转移与收缩协方差高斯采样（DC）**
   先执行符号保持幂变换平滑幅值分布：
   $$\hat{\mathbf{z}} = \operatorname{sign}(\tilde{\mathbf{z}}) \odot (|\tilde{\mathbf{z}}| + \varepsilon)^{\lambda_{\text{tukey}}}, \quad \lambda_{\text{tukey}}=0.5$$
   随后在缓存的 19 个基类统计库中检索最近 Top-$K$ 基类（$K=4$），支持两种推理校准形态：（a）**Top-$K$ 原型矩转移（Proto-DC）**，按支持集样本量自适应融合基类先验均值；（b）**收缩协方差高斯虚拟采样（Gaussian Cov-DC）**，遵循 Yang 等人 [3] 计算 Ledoit-Wolf 风格收缩协方差矩阵（$\beta_{\text{cov}}=0.25$），经 Cholesky 分解为每个小样本新类生成 40 个虚拟支持样本并求解对偶岭回归多分类器。

### 3.4 对比式证据重排与双头 NLI 事实一致性校验闭环

针对 Cuconasu 等人 [12] 揭示的强干扰噪声退化与大模型幻觉问题，系统在后端串联三道防线：

1. **防线① 零泄露对比交叉重排滤噪**：训练与验证负样本严格隔离于对应数据划分（与测试集 0 重叠），并引入 50% 标题遮蔽样本防止模型走“标题字面匹配捷径”。微调 `bge-reranker-base` [5] 联合优化 Listwise InfoNCE、概率边际排序与标签平滑（`0.05`）标定 BCE 损失：
   $$\mathcal{L}_{\text{rerank}} = 0.5\mathcal{L}_{\text{InfoNCE}}(\tau_r) + 0.5\mathcal{L}_{\text{margin}}(m=0.30) + 0.60\mathcal{L}_{\text{BCE}}^{\text{ls}}(w_+=1.5)$$
   推理期先由真实的 Stage 1–3 图谱实体链接与稠密双编码器共同召回候选证据（彻底杜绝任何预言机真值注入），再经重排器按阈值 $\tau_{\text{rerank}}=0.30$ 滤除噪声，保留高信度 Top-3 证据进入上下文。
2. **防线② 双阶段保守拒答门控与精准拒答识别**：若图谱搜索无合法可达路径或重排后 Top-1 证据分低于拒答阈值 $\tau_{\text{reject}}=0.20$，系统直接触发保守拒答；同时升级 `is_abstention_text()` 为首句表态与实质陈述感知判定，仅当回答以拒答句起首或缺乏实质事实陈述时才判定为全局拒答，彻底修复末尾附加谨慎说明（如“摘要未提及更多细节”）被误判为整句拒答的缺陷。
3. **防线③ 温度标定双头 NLI 事实一致性校验与增益门控自修正**：在 `Erlangshen-Roberta-110M-NLI` [17] 上构建交叉蕴含头（$P_{\text{entail}}$）与 256 维事实对比投影头（$S_{\text{con}}$），在零泄露训练集上构造五类真实细粒度扰动负样本（数值篡改、语义矛盾、跨论文错配、强化细粒度实体替换与“真句+伪造子句”局部编造 `partial_fabrication`，共 1,800 训练 / 360 验证对）联合微调，并在验证集上执行**后处理温度标定**（最小化验证 NLL 拟合 $T=1.15$）与 **FPR $\le 10\%$ 约束下的最优 F1 阈值寻优**（$\tau_{\text{cal}}=0.445$）；推理期保护英文姓名首字母与学术缩写（避免 `K.`、`et al.`、`U.S.` 误断句）后逐句计算 $S_{\text{fact}} = 0.65 \sigma(z_{\text{entail}}/T) + 0.35 S_{\text{con}}$，结合全局均分与最弱句底线触发诊断与单轮自修正，仅当原稿严重失实（$<0.38$）触发合法拒答或修正后忠实度净增益 $\Delta \ge 0.03$ 时采纳修正稿，彻底避免误杀忠实回答。

### 3.5 FastAPI 前后端实时消融系统实现

系统采用清晰的前后端分离架构并在 `backend/app.py` 与 `frontend/` 中完整交付 [18]：
- **FastAPI 异步后台与在线演示包严格隔离（`backend/app.py`）**：启动生命周期内预加载统一知识图谱、GA 参数、路径分类器、LFCU 校准器、微调重排器与双头 NLI 校验器，对外提供 **6 组 `/api/*` 业务 REST 接口**（`/api/health`、`/api/presets`、`/api/qa/ask`、`/api/search/compare`、`/api/calibration/diagnose`、`/api/experiments/summary`）以及 **1 个 `/` 前端入口视图路由**。其中 `/api/qa/ask` 支持实时传参动态开关各模块并调节 0%/30%/50% 噪声比例。为兼顾学术基准严谨性与交互问答广度，在线演示服务通过 `include_demo_corpus=True` 额外挂载一份含 28 篇经典 AI 基础文献（Transformer、BERT、RAG、LoRA、A\*、MCTS、分布校准等）的隔离证据包（`data/evidence/classic_ai_demo.jsonl`，独立缓存 `dense_index_demo.npz`）；而全部离线评测脚本默认保持 `include_demo_corpus=False`，确保与 3,000 篇评测语料 100% 物理隔离、零实验污染（并纳入自动化回归测试）。
- **零 CDN 现代 AI 科研工作台前端（`frontend/`）**：采用左侧导航与本地历史回看栏 + 右侧主推理画布架构，支持浅色科研与深色实验室双主题一键切换（全部本地离线 ECharts 5 图表自动重绘适配）。内置四大交互视图：（1）**01 · 多跳推理与防幻觉工作台**，集成五阶段实时推理进度条（`LLM规划 → 分布校准 → 多跳搜索 → 对比重排 → NLI核验`）、一键**左右分屏消融对照模式**（并行对比无防护 Vanilla Dense RAG 与全链路 KGQA-Hybrid Full）、可按`全部 / 已保留 / 拦截噪声`筛选的置信度证据面板、支持全屏放大的 ECharts 力导向多跳搜索树、逐句 NLI 核验进度条及一键导出 Markdown 推理报告；（2）**02 · 七内核多跳搜索对比**；（3）**03 · 小样本特征校准诊断**；（4）**04 · 全量实验看板与案例审计**。单条 `.\start.ps1` 命令即可跨机一键启动。

---

## 四、测试结果与分析

### 4.1 测试环境

- **操作系统**：Windows 11 x64
- **GPU**：NVIDIA GeForce RTX 4070 Laptop GPU（8 GB VRAM，CUDA 12.8）
- **Python 与框架**：Python 3.11.17（64 位独立 `.venv`），PyTorch `2.11.0+cu128`，Transformers `5.27.1`，FastAPI `0.168.4`
- **LLM 后端**：DeepSeek API（`deepseek-chat`，配合 SHA-256 磁盘断点缓存保障可复现性）

### 4.2 评价指标体系

- **多跳搜索指标（实验一）**：区分确定性引擎（单次确定运行 `det(1)`）与随机引擎（MCTS / Hybrid-MCTS 5 种子均值 ± 标准差 `rng(5)`），统一报告 Hits@1 准确率、多答案 **Macro-F1**、平均扩展节点数（Expanded）、平均步数、有界冗余占比（`[0, 1]`）、答案覆盖率及路径分类器验证/测试集 AUROC 与 Balanced Accuracy。
- **特征校准指标（实验二）**：36 类不相交（19 基类 / 17 新类）5-way 1-shot / 5-shot 200-episode 平均准确率 ± 95% CI、**配对 Bootstrap 95% 置信区间与双侧 Wilcoxon 符号秩检验 $p$ 值**；长尾实体链接 Recall@1 / Recall@5 / MRR；以及在**实际部署混合比**（`blend=0.0` 与 `blend=0.05`）下如实计算的 `base_dist_l2`、尺度不变 Fisher 判别比与通道偏度 `|Skew|`。
- **幻觉抑制与自由问答指标（实验三/四/五）**：检索 R@1 / R@3 / MRR、强干扰噪声滤除率、综合准确率、幻觉率（↓）、**拒答 Precision / Recall / F1**、误拒率（False Abstention）、**已作答子集忠实度（Answered Faithfulness）与全量忠实度分离报告**，以及 151 条真实 LLM 输出上的校验器 ROC-AUC / Balanced Accuracy / F1。

### 4.3 实验一：六内核多跳搜索、开放压力测试与改进非饱和 GA 分析

在 Dataset-A 测试集（139 题）上同步评估标准约束与**开放干扰关系压力测试（无单步死路前瞻、中间跳放开全部图谱关系）**。路径价值分类器（13 维非预言机结构特征，14,223 条训练前沿样本）在标准验证/测试集上取得 AUROC `0.6961` / `0.7286`（Balanced Acc `60.95%` / `63.54%`），在开放压力验证/测试集上进一步提升至 **AUROC `0.8118` / `0.8261`**（Balanced Acc **`75.68%` / `76.49%`**）。两种设定下的主对比结果如表 2 及图 2 所示：

| 搜索引擎（评估模式） | 标准约束 B=100<br>Hits@1 / F1 / 扩展 / 冗余 | 压力测试 B=20<br>Hits@1 | 压力测试 B=100<br>Hits@1 | 压力测试 B=100<br>Macro-F1 | 压力测试 B=100<br>平均扩展节点 | 压力测试 B=100<br>冗余占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BFS（`det(1)`） | 97.12% / 0.6951 / 16.73 / 24.35% | 40.29% | 69.06% | 0.5518 | 46.30 | 52.14% |
| Manual-A\*（`det(1)`） | 97.12% / 0.6951 / 14.65 / 21.16% | 57.55% | 77.70% | 0.5799 | 31.75 | 39.30% |
| Legacy-GA-A\*（原饱和 GA，`det(1)`） | 100.00% / 0.7021 / 3.00 / 0.00% | 85.61% | 93.53% | 0.6528 | 7.88 | 11.88% |
| **Improved-GA-A\*（改进帕累托 GA）** | 100.00% / 0.7021 / 3.00 / 0.00% | 92.81% | 95.68% | 0.6641 | 4.04 | 3.09% |
| **Hybrid-A\*（完整混合 A\*）** | 100.00% / 0.7021 / 3.00 / 0.00% | 94.24% | 95.68% | 0.6641 | **3.80** | **2.52%** |
| MCTS（`rng(5)`） | 100.00% / **0.9541** / 5.72 / 16.84% | 92.95% | 96.26 ± 1.29% | 0.7639 | 7.36 | 29.46% |
| **Hybrid-MCTS（`rng(5)`）** | 100.00% / 0.9440 / 5.70 / 16.88% | **96.12%** | **97.12 ± 1.69%** | **0.7779** | 5.62 | 17.56% |

![图 2  实验一：六内核多跳搜索与改进非饱和 GA 在开放压力测试下的性能对比](../outputs/figures/fig2_search_ga_pareto.png)

关键分析结论：
1. **诚实界定标准约束饱和现象与开放压力测试的真实价值**：在提供完美关系链与单步前瞻的标准约束图上，中间跳不存在真实死路，因此 `Legacy-GA-A*`、`Improved-GA-A*` 与 `Hybrid-A*` 均达到理论下界 `3.00` 扩展节点与 `100.00%` Hits@1（4 跳题精确 `4.00` 节点，较 BFS `34.25` 节点压缩 88.3%）。一旦移除单步前瞻并放开中间跳干扰关系（开放压力测试），BFS 准确率骤降至 `69.06%`（扩展 `46.30`、冗余 `52.14%`），充分暴露出无剪枝搜索的分支爆炸缺陷。
2. **非饱和帕累托 GA 彻底破除验证集平台停滞**：在压力测试验证集上，原饱和 GA 的 3 个种子全部冻结于平台 `0.78582`（平均扩展恶化至 `7.41–9.77`）；改进非饱和 GA 持续释放梯度，将测试集扩展节点数由 Legacy-GA 的 `7.88` 压降至 **`4.04`（降幅 48.7%）**，冗余占比由 `11.88%` 压降至 `3.09%`，且在 Budget=20 紧预算下将 Hits@1 由 `85.61%` 拉升至 `92.81%`。
3. **路径价值分类器与符号软规则在压力消融中的实证增益**：在开放压力测试 Budget=20 消融中，`Hybrid-A* (Full)` 取得 `94.24%` Hits@1 与 `3.71` 扩展节点，高于去掉软规则（`93.53%`, `3.85`）、去掉路径分类器（`92.81%`, `3.87`）、同时去掉两者（`92.81%`, `3.92`）以及退回手工启发（`74.10%`, `8.93`）；在多答案探索上，**Hybrid-MCTS** 以更低扩展代价（`5.62` vs 原生 MCTS `7.36`，降幅 **23.6%**；冗余率 `17.56%` vs `29.46%`，降幅 **40.4%**）同时刷新最高 Hits@1（**`97.12%`**）与多答案 Macro-F1（**`0.7779`**），并且全部搜索耗时均在 `0.04–0.77 ms`/题，相较依赖 LLM 逐跳打分的 ToG [6]（11–14 次 LLM 调用/题）实现了数量级的在线延迟压缩，与 RoG [7] / SubgraphRAG [9] 的轻量化图检索理念高度一致。

### 4.4 实验二：36 类小样本特征分布校准消融、显著性与漂移诊断

在彻底剥离类标签文本、严格剔除全部 250 篇 Dataset-B 测试论文后构建的 **36 类不相交学术语义基准（19 基类 / 17 未见新类，$C(17,5)=6{,}188$ 个独立 5-way 任务）** 上，8 种校准变体在相同 200 个配对 episodes 上的消融结果如表 3 及图 3 所示：

| 校准策略变体（36 类不相交，200 配对 Episodes） | 5-way 1-shot（±95% CI） | 相对 Raw BGE（1-shot） | 5-way 5-shot（±95% CI） | 相对 Raw BGE（5-shot） |
| :--- | :---: | :---: | :---: | :---: |
| Raw BGE（无校准基线）[5] | 57.32 ± 1.48% | — | 76.36 ± 1.13% | — |
| + ReLU-Tukey（原视觉 CNN 变换） | 57.36 ± 1.39% | +0.04% | 76.41 ± 1.15% | +0.05% |
| + Signed-Tukey（双向符号保持） | 57.56 ± 1.45% | +0.24% | 76.62 ± 1.17% | +0.26% |
| + Signed-Tukey + Top-$K$ Proto-DC（纯推理） | 60.45 ± 1.42% | +3.13% | 77.25 ± 1.17% | +0.89% |
| + Signed-Tukey + Gaussian Cov-DC（Yang 等人 [3]） | 61.59 ± 1.37% | +4.27% | 77.52 ± 1.18% | +1.16% |
| + 几何保持型 LFCU + CORAL-lite（仅训练期） | 64.98 ± 1.50% | +7.66% | **78.85 ± 1.13%** | **+2.49%** |
| **Full Dual-Stage（LFCU + Signed-Tukey + Proto-DC）** | **66.00 ± 1.55%** | **+8.68%** | 78.71 ± 1.15% | +2.35% |
| Full Dual-Stage + Gaussian Cov-DC（协方差采样） | 65.62 ± 1.45% | +8.30% | 78.76 ± 1.18% | +2.40% |

![图 3  实验二：小样本特征分布校准消融、统计显著性与流形诊断可视化](../outputs/figures/fig3_calibration_drift.png)

关键发现与严格统计检验：
1. **高度显著的双阶段协同增益（配对 Bootstrap + Wilcoxon 检验）**：在无训练参数的纯推理阶段，引入 Top-$K$ 原型矩转移（Proto-DC）与收缩协方差高斯采样（Gaussian Cov-DC）[3] 分别将 1-shot 推高 +3.13%（`60.45%`）与 +4.27%（`61.59%`），直接印证了协方差采样在极低样本下的先验补强能力；叠加阶段一有界残差 LFCU + 恒等锚点正则后，**Full Dual-Stage (Proto-DC)** 取得全实验最高 1-shot 准确率 **`66.00%`**（相对 Raw BGE 配对均值差 $\Delta = +8.68\%$，Bootstrap 95% CI `[+7.62%, +9.74%]`，Wilcoxon $p = 2.71\times 10^{-27}$，200 轮中 170 胜 / 10 平 / 20 负；相对 ReLU-Tukey $\Delta = +8.64\%, p = 1.69\times 10^{-27}$），5-shot 提升至 `78.71%`（$\Delta = +2.35\%, p = 5.81\times 10^{-11}$）；**Full + Gaussian Cov-DC** 则在 5-shot 略优（`78.76%`，$\Delta = +2.40\%, p = 6.43\times 10^{-9}$），两者在配对检验中无显著差异（$p = 0.265 / 0.755$）。Top-$K$ 扫描显示 $K=2$（`66.30%`）与 $K=4$（`66.00%`）均优于 $K=8$（`65.41%`），表明过宽基类邻域会引入跨类干扰。
2. **实际部署混合比下的诚实漂移与偏度诊断**：本文摒弃不切实际的高混合比报告，严格在真实部署参数下统计流形变化：原始 BGE 的 `base_dist_l2 = 0.3199`、尺度不变 Fisher 判别比 = `0.2782`、通道平均偏度 `|Skew| = 0.1628`；经过有界残差 LFCU + Signed-Tukey 后，在 `blend=0.0`（episodic 评测）与 `blend=0.05`（在线链接）下，**Fisher 类间/类内判别比分别跃升至 `0.3578`（+28.6%）与 `0.3857`（+38.6%）**；同时如实观察到 `base_dist_l2` 升至 `0.4003` / `0.3879`（+25.1% / +21.3%，反映新类在更具判别力的校准空间中与基类边界拉开），且 `|Skew|` 由 `0.1628` 增至 `0.4387` / `0.4344`（+169.5% / +166.8%，系双向 Signed-Tukey 对高维近零通道做 $\lambda=0.5$ 幂次拉伸所致），说明校准增益的核心机制是**提升类间 Fisher 判别度与抑制 1-shot 原型方差**，而非单调压缩单通道偏度。
3. **独立长尾实体语义链接验证**：在 150 题未见长尾实体语义链接测试（`blend=0.05`）中，校准后系统不仅未出现此前无约束训练导致的性能回退，反而将 Recall@1 由 Raw BGE 的 `82.00%`（MRR `0.8853`）小幅提升至 **`82.67%`**（LFCU + Signed-Tukey MRR `0.8909`，Full Dual-Stage MRR `0.8898`，Recall@5 稳定保持 `96.67%`）。

### 4.5 实验三 & 实验四：对比式重排、双头 NLI 校验与强干扰噪声鲁棒性分析

#### 1. 零泄露模块④⑤本地 GPU 微调结果
在 RTX 4070 8GB 上严格隔离训练/验证/测试划分（`train_test = val_test = train_val = 0`）完成 3 轮微调：
- **对比交叉重排器（`bge-reranker-base`）**：在 1,200 条标准+标题遮蔽混合样本上训练后，标准验证集（120 题）达到 MRR `0.9958` / Top-1 `99.17%`（正样本均分 `0.9739` vs 负样本 `0.0618`）；在更具挑战的**标题遮蔽语义验证集（120 题）**上达到 **MRR `0.8444` / Top-1 `72.50%`**（正 `0.5520` vs 负 `0.2092`），证实模型习得了真实的语义相关性而非简单标题字面匹配。
- **双头 NLI 事实校验器（`Erlangshen-Roberta-110M-NLI`）**：在 1,800 条训练 / 360 条验证的五类细粒度负样本（强化 `entity_swap` 与 `partial_fabrication`）上完成 3 轮微调并执行验证集后处理温度标定（$T=1.15, \tau_{\text{cal}}=0.445$，ECE 由 `0.0685` 降至 `0.0668`，FPR 严控于 `8.33%`），验证集准确率由 `82.64%` 提升至 **`91.25%`**（幻觉检出 F1 **`91.21%`**），五类细分检出率分别为：局部编造 `100.00%`、跨论文错配 `93.75%`、数值篡改 `93.75%`、语义矛盾 `85.42%`、细粒度实体替换 **`80.77%`**（较强化前 `66.67%` 提升 **+14.1 个百分点**）。

#### 2. 实验三：30% 顶部强干扰噪声下的八框架主对比（含 BM25 与 CRAG 基线）
彻底移除预言机 `kg_boost`（改为真实 Stage 1–3 图谱实体链接召回）、统一文档与查询未归一化校准尺度（`doc_raw_unnorm`）、给予 `Native LLM` 公平的允许拒答提示词，并将 30% 强干扰噪声文档直接交错注入候选 Top-3 位置后，在 Dataset-B 分层测试子集（100 题 = 80 可答 + 20 不可答）上同步引入经典强词法基线 **BM25 + Zero-Shot Reranker** 与 **CRAG 三态纠正检索（Correct / Ambiguous / Incorrect + 句级精炼）[11]**，八框架对照如表 4 及图 4 所示：

| 评测框架（30% 顶部强干扰噪声，100 题） | R@1 / R@3 / MRR | 综合准确率 | 幻觉率 ↓ | 拒答 P / R / F1 | 已作答忠实度<br>（全量忠实度） | 噪声滤除率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native LLM（允许拒答公平提示） | 0.000 / 0.000 / 0.000 | 40.0% | **41.0%** | 25.0% / 35.0% / 29.2% | 0.4220 (0.5877) | 0.0% |
| Vanilla Dense RAG（无重排） | 0.625 / 0.913 / 0.744 | 85.0% | 1.0% | 57.6% / 95.0% / 71.7% | 0.7171 (0.8104) | 49.5% |
| CRAG（三态纠正检索，Yan 等人 [11]） | 0.963 / 0.963 / 0.963 | 85.0% | 1.0% | 57.6% / 95.0% / 71.7% | **0.7229** (0.8143) | 91.5% |
| BM25 + Zero-Shot Reranker（经典 IR 强基线） | **1.000 / 1.000 / 1.000** | 89.0% | 1.0% | 64.5% / 95.0% / 78.4% | 0.6987 (0.7921) | 97.5% |
| KG-Search + Direct Gen（真实图谱链接） | 0.750 / 0.988 / 0.848 | 90.0% | 1.0% | 67.9% / 95.0% / 79.2% | 0.7118 (0.7925) | 53.5% |
| KG + Calib + Zero-Shot Reranker（零样本） | **1.000 / 1.000 / 1.000** | **91.0%** | 1.0% | 69.0% / 95.0% / **81.6%** | 0.7118 (0.7954) | 97.0% |
| KG + Calib + FT-Reranker（w/o Verifier） | **1.000 / 1.000 / 1.000** | 90.0% | 1.0% | 66.7% / 95.0% / 80.0% | 0.7068 (0.7948) | **100.0%** |
| **KGQA-Hybrid Full（+ 标定 NLI Verifier）** | **1.000 / 1.000 / 1.000** | **90.0%** | 1.0% | 66.7% / 95.0% / 80.0% | 0.7181 (**0.8027**) | **100.0%** |

![图 4  实验三：30% 顶部强干扰噪声下八种框架（含 BM25 / CRAG / 零样本与微调重排）综合对比](../outputs/figures/fig4_hallucination_comparison.png)

关键发现与深度剖析：
1. **超越 BM25+重排与 CRAG，微调重排实现 100% 噪声隔离**：在 30% 强干扰噪声下，`Vanilla Dense RAG` 的 R@1 跌至 `0.625`、准确率 `85.0%`；`CRAG` 通过三态评估与句级精炼将 R@1 提至 `0.963`、噪声滤除提至 `91.5%`，但句级截断损失了部分多句上下文导致综合准确率仍为 `85.0%`；经典强基线 `BM25 + Zero-Shot Reranker` 借助题面精确词匹配取得 `1.000` 召回与 `89.0%` 准确率（滤噪 `97.5%`）；而修复文档校准未归一化尺度后，本文微调重排与完整框架将 R@1/R@3/MRR 全部拉满至 **`1.000`**、噪声滤除率达到 **`100.0%`**、综合准确率 **`90.0%`**。
2. **温度标定消除校验器准确率回撤并实现等算力自修正正收益**：经温度标定（$T=1.15, \tau=0.445$）与保守拒答采纳保护后，`KGQA-Hybrid Full` 彻底消除了此前微调前 `-1%` 的准确率回撤（与 `w/o Verifier` 持平 **`90.0%`**，同时将已作答忠实度提升 `+0.0113` 至 `0.7181`）。更关键的是，为正面回应 Kamoi 等人 [15] 对“等算力自修正”的质疑，本文在 50 题高幻觉生成流（`Native LLM` 原始准确率 `42.0%`、幻觉率 `50.0%`）上直接对比了**等算力盲目自修正（2x LLM，无外部校验器）**与**本文外部 NLI 引导自修正（$\le$2x LLM）**（图 7b）：等算力盲目自修正仅将准确率微增 2 个百分点至 `44.0%`（幻觉率 `34.0%`），印证了 Kamoi 等人“纯内在自修正收效甚微”的论断；而接入本文温度标定双头 NLI 校验器后，系统检出 23 条风险回答、采纳 21 次修正，**净救回 16 条真实幻觉**，将准确率大幅拉升至 **`72.0%`**（较等算力基线 **+28.0 pp**）、幻觉率骤降至 **`18.0%`**（**-32.0 pp**）。

#### 3. 实验四：强干扰噪声退化曲线、阈值敏感性与真实 LLM 幻觉核验评测
在 50 题子集上执行 0% / 30% / 50% 顶部强干扰噪声扫描、$\tau_{\text{reject}} \in [0.10, 0.75]$ 阈值扫描，并在 151 条真实非拒答 LLM 输出上独立评估温度标定前后的 NLI 校验器（图 5）：

![图 5  实验四：强干扰噪声退化趋势与重排拒答阈值敏感性分析](../outputs/figures/fig5_noise_threshold_sensitivity.png)

1. **强干扰噪声退化与 100% 滤噪护城河**：随着顶部强干扰噪声从 0% 升至 30% 再到 50%，`Vanilla Dense RAG` 的 R@1 由 `87.5%` 断崖跌至 `62.5%` 与 **`42.5%`**，综合准确率在 50% 噪声下下滑至 **`74.0%`**；`KG-Search + Direct Gen` 在 50% 噪声下 R@1 降至 `72.5%`、准确率降至 `82.0%`；而采用微调对比重排器的完整框架在 0%–50% 全噪声区间始终将 R@1 锁定在 **`100.0%`**、噪声滤除率 **`100.0%`**、综合准确率稳定 **`92.0%`**（阈扫 $\tau \ge 0.60$ 时幻觉率进一步压至 `0.0%` 且维持 `92.0%` 准确率与 `100.0%` 不可答拒答召回）。
2. **真实 LLM 幻觉输出上的校验器全面胜出零样本基线**：在从 Native LLM 与 Vanilla Dense RAG（30%/50% 噪声）收集的 **151 条真实非拒答生成样本（30 条真实幻觉 / 121 条忠实回答）** 上，经五类负样本微调与温度标定后的双头 NLI 校验器在**全部五项指标上全面超越零样本 `Erlangshen-NLI`**：**ROC-AUC `0.778`**（vs 零样本 `0.750`）、**Balanced Acc `71.4%`**（vs `68.8%`）、**F1 `50.6%`**（vs `48.0%`）、**Precision `40.8%`**（vs `40.0%`）、**Recall `66.7%`**（vs `60.0%`），达到与 MiniCheck [14] 真实基准评测一致的工程水平。

### 4.6 实验五：40 题自由问答、异构独立裁判交叉一致性与跨图跨文复合评测（实验六）

#### 1. 实验五（Dataset-C）与非 DeepSeek 异构裁判 Cohen's $\kappa$ 检验
在 Dataset-C（40 道端到端自由问答）上，本文对照 **Vanilla Dense RAG（30% 噪声）基线**执行严格三联与 LLM-as-a-Judge 评测（表 5 及图 6），并将 40 题核验明细导出至 `outputs/exp5_human_audit.md`。为消除 `deepseek-chat` “既当选手又当裁判”的同家族偏好质疑，本文额外构建完全独立于 DeepSeek 的**本地异构裁判**（零样本 `BAAI/bge-reranker-base` 参考答案语义匹配 + 零样本 `Erlangshen-Roberta-110M-NLI` 证据蕴含校验 + 结构化实体/拒答规则），对全部 40 题 × 2 系统（共 **80 条判定**）执行交叉一致性复核：**全量 80 条判定观察一致率达 `95.0%`，Cohen's $\kappa = 0.8885$**（几乎完全一致）；在纯文本 LLM 裁判子集（`evidence_rag`，20 条）上一致率 `80.0%`、$\kappa = 0.4937$，证明主结论不依赖单一裁判模型偏好。

| 自由问答子类别（40 题严格评测） | 题数 | Vanilla Dense RAG 基线<br>（30% 噪声） | **KGQA-Hybrid Full**<br>（严格规则） | 关键诊断观察 |
| :--- | :---: | :---: | :---: | :--- |
| 多跳图谱问答（2–4 跳，`multi_hop_kg`） | 20 | 0/20 (0.0%) | **18/20 (90.0%)** | 宽松答案命中 20/20；严格三联下如实判负规划/链接偏差的 `f14`、`f20`（链接率 `95.0%`、规划一致率 `90.0%`） |
| 含噪论文证据问答（30% 噪声，`evidence_rag`） | 10 | 7/10 (70.0%) | **10/10 (100.0%)** | 升级 `is_abstention_text()` 后，原误判题 `e03`（《KBot》）与 `e08` 全部恢复正确通过 |
| 不可答摘要题（`unanswerable_evidence`） | 5 | 5/5 (100.0%) | **5/5 (100.0%)** | 重排置信度门控主动拦截 |
| 图外虚构实体陷阱题（`out_of_graph_trap`） | 5 | 5/5 (100.0%) | **5/5 (100.0%)** | 虚构学者与火星大学陷阱全部零幻觉拒答 |
| **端到端严格总计 / 拒答 F1** | **40** | **17/40 (42.5%)** / F1 **46.5%** | **38/40 (95.0%)** / F1 **100.0%** | 相对基线提升 **+52.5 个百分点**；异构裁判交叉一致性 **$\kappa = 0.8885$** |

![图 6  实验五：端到端自由问答基线对比与双头事实校验器收敛分析](../outputs/figures/fig6_freeform_and_verifier.png)

#### 2. 实验六（Dataset-D）：跨图谱两跳引用 + 多文档综合 + 虚假前提复合评测
为彻底消除“多跳图题与单论文文题相互割裂”的评测局限，本文从 `KG-Evidence-Unified` 自动挖掘构建了 **25 题端到端复合基准 `Dataset-D`**（15 题两跳 `引用→引用` 关联多篇证据库论文的跨文档综合题 + 5 题虚假前提陷阱 + 5 题跨文档缺失条件陷阱，全部叠加 30% 强干扰噪声）。该任务强制单题同时依赖全部五大模块（校准实体链接 → 两跳 Hybrid-A\* 定位多篇目标论文 → 多子查询对比重排滤除 30% 噪声 → 跨文档证据综合 → 标定 NLI 核验/拒答），结果如表 6 及图 7 所示：

| 复合评测框架（Dataset-D，25 题，30% 强干扰噪声） | 综合准确率 | 可答跨文综合<br>(15 题) | 虚假前提 / 缺失条件拒答<br>(5+5 题) | 幻觉率 ↓ | 多文档召回<br>MultiDocRec@4 | 噪声滤除率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native LLM | 40.0% | 0.0% | 100.0% / 100.0% | 0.0% | 0.0% | 0.0% |
| Vanilla Dense RAG（30% 噪声） | 40.0% | 0.0% | 100.0% / 100.0% | 0.0% | 0.0% | 30.0% |
| KG 2-Hop + Direct Gen（无重排与核验） | 80.0% | 66.7% | 100.0% / 100.0% | 4.0% | 68.3% | 42.0% |
| **KGQA-Hybrid Full（五模块全链路协同）** | **100.0%** | **100.0%** | **100.0% / 100.0%** | **0.0%** | **100.0%** | **100.0%** |

![图 7  实验六：跨图跨文五模块协同复合评测与等算力自修正对照分析](../outputs/figures/fig7_composite_and_rescue.png)

实验六清晰证实了五大模块的不可替代性：`Native LLM` 与 `Vanilla Dense RAG` 因缺乏两跳图谱推理能力，在 15 道跨引用多文档题上召回与准确率均为 `0.0%`；仅启用两跳图谱搜索而不做重排与核验（`KG 2-Hop + Direct Gen`）虽将准确率拉升至 `80.0%`，但仍有 `58%` 强干扰噪声渗入上下文，导致多文档召回仅 `68.3%`、可答题掉至 `66.7%` 且出现 `4.0%` 幻觉；唯有完整 `KGQA-Hybrid Full` 通过两跳搜索与分解式对比重排将 `MultiDocRec@4` 与噪声滤除率同步推至 **`100.0%`**，在全部 15 道跨文档综合题与 10 道高难虚假前提/缺失条件陷阱题上实现 **`100.0%` 准确率与 `0.0%` 幻觉率**。

#### 3. FastAPI 现代科研工作台全神经在线实测
如图 8 所示，FastAPI 后台与升级后的零 CDN 现代科研工作台前端已通过全量离线与全神经在线联调（`LLM 在线 · 校准 就绪 · 重排 就绪 · NLI 就绪`，`3000+28 证据`）：6 组 `/api/*` 业务接口与 `/` 前端入口均稳定返回 `200 OK`；实测多跳预设问题“Federico Lebrón 的合作者在哪个机构工作？”时，顶部五阶段流水线同步点亮，Hybrid-A\* 仅扩展 2 个节点即精准定位目标机构（`Google (United States)` 与 `University of Southern California`），NLI 逐句事实核验综合得分达 `52.5%`（超过标定阈值 `44.5%`，英文姓名缩写 `Sumit K. Sanghai` 完整保留不断句），下方同步渲染交互式 ECharts 多跳搜索树与符号验证路径证据卡；针对“Transformer 的核心架构是什么？”（30% 噪声）与图外虚构陷阱题，系统亦可分别精准拦截 2 条干扰噪声（NLI 通过 `74.5%`）、支持一键左右分屏消融对照（Vanilla Dense RAG vs KGQA-Hybrid Full），或主动触发保守拒答 `ABSTAIN`。

![图 8  KGQA-Hybrid 现代科研工作台全神经在线实测界面（五阶段流水线、NLI 逐句核验与 Hybrid-A* 搜索树）](../outputs/figures/fig_ui_system.png)

---

## 五、问题与改进思路

### 5.1 实践中遇到的核心问题及解决办法

1. **问题一：遗传算法步数适应度截断饱和与标准约束图“无死路”评测盲区**  
   - *现象*：原适应度 $\text{Acc} - 0.2\min(1, \bar{S}/4)$ 在验证集陷入平台停滞；且在提供完美关系白名单与单步前瞻的标准设定中，所有 GA/混合内核退化为相同 3.00 扩展节点，无法检验路径价值分类器与软规则的真实贡献。  
   - *解决*：提出对数平滑非饱和帕累托适应度 $F_{\text{pareto}}(\boldsymbol{\theta})$，同时新增禁用单步前瞻且放开中间跳全部关系的**开放干扰压力测试**，在真实死路与干扰边下证实改进 GA 压缩扩展 48.7%、Hybrid-A\* 与 Hybrid-MCTS 取得可量化的组件级净增益；并修正了 `redundancy_ratio` 分母定义使其严格有界于 `[0, 1]`。
2. **问题二：RAG 评测中的预言机泄露、噪声排序错位与标题捷径隐患**  
   - *现象*：早期实验脚本在检索阶段曾直接读取真值论文 ID，且噪声文档追加在 `top_n` 之后从未真正进入无重排基线的 Top-3 上下文，导致 0%–50% 噪声曲线异常平坦；同时微调负样本跨测试集采样且全部题面携带完整论文标题，使重排器退化为字面匹配。  
   - *解决*：彻底移除预言机真值访问（改由真实 Stage 1–3 图谱实体链接召回），将强干扰噪声交错注入 Top-3 槽位，严格锁定训练/验证负样本 0 测试集重叠并加入 50% 标题遮蔽样本，同时新增零样本 `bge-reranker-base` 对照与真实 LLM 幻觉输出上的校验器 ROC-AUC 基准测试。
3. **问题三：小样本基准类标签泄露、测试污染与低统计功效**  
   - *现象*：初版 19 类（仅 7 个新类、21 种 5-way 组合）基准在实体输入文本中保留了类标签前缀，且基类包含测试集论文；漂移指标曾使用未实际部署的 `blend=0.35` 且未披露 `|Skew|` 上升。  
   - *解决*：彻底剥离全部类标签字符串、排除全部 250 篇 Dataset-B 测试论文并扩展至 **36 个不相交类别（19 基类 / 17 新类，6,188 种任务）**，实现 Yang 等人 [3] 收缩协方差高斯采样，引入配对 Bootstrap 与 Wilcoxon 显著性检验，并在真实部署混合比（`blend=0.0` / `0.05`）下如实报告 `base_dist_l2`、Fisher 判别比与 `|Skew|`。
4. **问题四：局部谨慎免责句误触发全局拒答（实验五 `e03`/`e08`）**  
   - *现象*：LLM 在准确回答论文核心内容后若附带“摘要未提及更多细节”，粗粒度关键词子串匹配会将其整句误标为拒答。  
   - *解决*：将 `is_abstention_text()` 升级为首句拒答表态与实质陈述长度联合判定，彻底消除误杀（实验五 `evidence_rag` 恢复 `10/10`，拒答精确率由 `83.3%` 跃升至 `100.0%`），并纳入 `tests/test_core.py` 自动化回归测试。
5. **问题五：文档校准尺度错配、英文缩写误断句与跨机渲染缺陷**  
   - *现象*：早期流水线在文档侧误将 L2 归一化向量送入未归一化基类统计标定的 LFCU 校准器导致余弦尺度压缩；英文姓名首字母（如 `Sumit K. Sanghai`）被句点正则误切；早期启动脚本硬编码 D 盘缓存路径，Word 导出存在残留。  
   - *解决*：在缓存中同步保存 `doc_raw_unnorm` 实现文档/查询/实体三侧尺度统一（使实验三 R@1/R@3 由 `0.988` 满格至 `1.000`、滤噪率达 `100.0%`）；在 `split_atomic_claims()` 中加入学术缩写与首字母保护；内置 `paper/template_scau.docx` 并完成零残留 Word/PDF 导出审计。

### 5.2 后续实验与优化方向建议

1. **迁移至公开大规模多跳基准与神经子图检索（P2 方向）**：在后续面向国际会议/期刊的延伸工作中，可将图存储层由单图 CSV 升级为按题流式加载的双向 Freebase 子图（接入 WebQSP 4,700 题与 CWQ 34,689 题），并用语义感知神经三元组打分（DDE + MLP / PCST）与支持合取、比较、计数、时序的查询 AST 替代现有手工图度分类器，直接与 RoG [7]、G-Retriever [8]、SubgraphRAG [9] 同台对标。
2. **扩充 AbstentionBench 公开跨场景拒答与 AUARC 评测**：尽管本文已在 Dataset-D 中引入虚假前提与跨文档缺失条件陷阱、并对双头 NLI 校验器完成了五类负样本强化微调（`entity_swap` 由 `66.67%` 提至 `80.77%`）、验证集温度标定（$T=1.15, \tau=0.445$）及等算力自修正正收益验证（救回 16 条真实幻觉），后续仍可在 AbstentionBench [16] 六大公开场景上绘制连续置信度的风险—覆盖曲线（AUARC）并检验多文档数值隐蔽冲突。
3. **全链路私有化端侧部署与多模型异构裁判**：可将本地毫秒级运行的 BGE 编码器、对比重排器与温度标定 NLI 校验器导出为 INT8 ONNX，对接本地 4-bit 量化开源大模型（如 Qwen2.5-7B）实现完全离线部署；并在本地异构 NLI/重排裁判（$\kappa = 0.8885$）之外进一步引入异构闭源大模型与多人双盲标注复核。

---

## 六、结论

### 6.1 全程回顾

本文紧扣人工智能从封闭符号推理迈向开放可信决策的核心挑战，围绕知识图谱多跳推理任务，系统整合了符号硬软约束与保守拒答门控、A\*/MCTS 混合状态空间搜索与非饱和帕累托遗传优化、面向双向语义空间的几何保持型小样本特征分布校准、零泄露对比式交叉重排与温度标定双头 NLI 事实一致性校验五大核心模块，完成了覆盖六大防泄露基准（含开放干扰压力测试、BM25/CRAG/等算力自修正对照、非 DeepSeek 异构裁判 $\kappa$ 检验与跨图跨文复合评测 Dataset-D）的完整实证研究与 FastAPI 现代科研工作台交付 [18]。

### 6.2 提炼收获

1. **以严格防泄露、强基线与复合评测倒逼真实方法论价值**：通过彻底清除预言机检索、修复噪声注入与文档校准尺度、增设 BM25+重排 / CRAG / 等算力盲目自修正对照以及跨图谱两跳+多文档复合基准 Dataset-D，实证厘清了每一模块的真实收益与边界——非饱和 GA 与混合搜索在开放干扰图上展现显著剪枝优势，微调对比重排器是抵御 50% 强干扰噪声的关键护城河，而经温度标定的双头 NLI 校验器在高幻觉流上以 +28.0 pp 显著超越等算力盲目自修正。
2. **确立“效率—判别力—可信度—一致性”多维协同评价体系**：单一准确率极易掩盖多答案漏召、噪声误拒、不可答编造与同家族裁判偏差；将有界冗余率、Macro-F1、配对统计显著性、噪声滤除率、拒答 F1、多文档召回 `MultiDocRec@4` 与异构裁判 Cohen's $\kappa$ 纳入统一闭环，才能客观度量开放 AI 系统的工程可靠性。

### 6.3 存在的不足与局限性

1. **图谱规模与公开基准跨语泛化局限**：为保证 GitHub 仓库轻量自包含与 8 GB 消费级显卡零门槛复现，主图谱保持在 10,597 实体与 3,000 篇论文证据规模，尚未直接在大规模英文 Freebase 公开基准（WebQSP / CWQ）上与 SubgraphRAG [9] 等方法同表对比；同时模块② 在 36 类 episodic 分类上增益显著（+8.68%），但在真实下游长尾实体链接上的绝对提升仍较温和（+0.67% R@1），面向顶会场景值得进一步精简或重构。
2. **跨裁判一致性与端侧离线生成**：尽管已引入完全独立于 DeepSeek 的本地异构裁判完成 80 条交叉复核（全量 $\kappa = 0.8885$），但在纯文本 `evidence_rag` 子集上一致性为中等（$\kappa = 0.4937$），未来引入更多异构大模型与人工双盲标注将进一步提升评测公信力；此外当前前端规划与答案综合仍依赖外部 LLM API，结合端侧量化开源模型实现完全离线闭环是下一步重要工程方向。

---

## 参 考 文 献

1. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107.
2. Kocsis, L., & Szepesvári, C. (2006). Bandit based Monte-Carlo planning. In *Proceedings of the European Conference on Machine Learning (ECML)* (pp. 282-293).
3. Yang, S., Liu, L., & Xu, M. (2021). Free lunch for few-shot learning: Distribution calibration. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
4. Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 9459-9474.
5. Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2024). C-Pack: Packed resources for general Chinese embeddings. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)* (pp. 641-649).
6. Sun, J., Xu, C., Tang, L., et al. (2024). Think-on-Graph: Deep and responsible reasoning of large language model on knowledge graph. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
7. Luo, L., Li, Y.-F., Haffari, G., & Pan, S. (2024). Reasoning on graphs: Faithful and interpretable large language model reasoning. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
8. He, X., Tian, Y., Sun, Y., Chawla, N. V., Laurent, T., LeCun, Y., Bresson, X., & Hooi, B. (2024). G-Retriever: Retrieval-augmented generation for textual graph understanding and question answering. In *Advances in Neural Information Processing Systems (NeurIPS)*, 37.
9. Li, M., Miao, S., & Li, P. (2025). Simple is effective: The roles of graphs and large language models in knowledge-graph-based retrieval-augmented generation (SubgraphRAG). In *Proceedings of the International Conference on Learning Representations (ICLR)*.
10. Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In *Proceedings of the International Conference on Learning Representations (ICLR)*.
11. Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). Corrective retrieval augmented generation (CRAG). *arXiv preprint arXiv:2401.15884*.
12. Cuconasu, F., Trappolini, G., Siciliano, F., Filice, S., Campagnano, C., Maarek, Y., Tonellotto, N., & Silvestri, F. (2024). The power of noise: Redefining retrieval for RAG systems. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)* (pp. 719-729).
13. Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W.-t., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 12076-12100).
14. Tang, L., Laban, P., & Durrett, G. (2024). MiniCheck: Efficient fact-checking of LLMs on grounding documents. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 8818-8847).
15. Kamoi, R., Zhang, Y., Zhang, N., Han, J., & Zhang, R. (2024). When can LLMs actually correct their own mistakes? A critical survey of self-correction of LLMs. *Transactions of the Association for Computational Linguistics (TACL)*, 12, 1417-1440.
16. Kirichenko, P., Ibrahim, M., Chaudhuri, K., & Bell, S. J. (2025). AbstentionBench: Reasoning LLMs fail on unanswerable questions. *arXiv preprint arXiv:2506.09038*.
17. Zhang, J., Gan, R., Wang, J., et al. (2022). Fengshenbang 1.0: Being the foundation of Chinese cognitive intelligence. *arXiv preprint arXiv:2209.02970*.
18. 本项目完整源代码与复现仓库：https://github.com/wanna95034/course-paper-repository
