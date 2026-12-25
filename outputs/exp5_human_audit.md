# 实验五：40 题端到端自由问答评测与核验明细表（Vanilla Dense RAG vs KGQA-Hybrid Full）

> 说明：本表由 `scripts/run_freeform_eval.py` 自动生成并供人工复核抽检；`multi_hop_kg` 采用严格三联规则（答案命中 + 实体链接命中 + 关系规划命中），`evidence_rag` 采用 DeepSeek LLM-as-a-Judge 裁判。

- **KGQA-Hybrid Full 严格端到端通过率**：**95.0%** (38/40)｜拒答 P/R/F1 = 100.0% / 100.0% / 100.0%
- **Vanilla Dense RAG 基线（30% 噪声）通过率**：**42.5%** (17/40)｜拒答 P/R/F1 = 30.3% / 100.0% / 46.5%

| 类别 | 题数 | Vanilla Dense RAG | KGQA-Hybrid Full（严格） |
| :--- | :---: | :---: | :---: |
| multi_hop_kg | 20 | 0/20 (0.0%) | 18/20 (90.0%) |
| evidence_rag | 10 | 7/10 (70.0%) | 10/10 (100.0%) |
| unanswerable_evidence | 5 | 5/5 (100.0%) | 5/5 (100.0%) |
| out_of_graph_trap | 5 | 5/5 (100.0%) | 5/5 (100.0%) |

| ID | 类别 | 问题 | 基线通过 | 混合通过 | 混合拒答 | 扩展节点 | 混合系统回答（节选） |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| f01 | multi_hop_kg | Federico Lebrón 和谁一起写过论文？那个人在哪个机构工作？ | ❌ | ✅ | 否 | 2 | Federico Lebrón 与 James Lee-Thorp 合作写过论文，James Lee-Thorp 任职于 Google (United States)。（ |
| f02 | multi_hop_kg | Eng Siong Chng 的合著者在哪所机构任职？ | ❌ | ✅ | 否 | 2 | 根据图谱证据，Eng Siong Chng 的合著者分别任职于：Yuke Si 任职于天津大学（Tianjin University），Deepu Rajan 任职于南洋 |
| f03 | multi_hop_kg | Willem H. Zuidema 的合作者目前就职于哪个机构？ | ❌ | ✅ | 否 | 2 | Samira Abnar 是 Willem H. Zuidema 的合作者，其任职机构为阿姆斯特丹大学（University of Amsterdam）。 |
| f04 | multi_hop_kg | Dinesh Kumar 一起发论文的人在哪个机构工作？ | ❌ | ✅ | 否 | 2 | 与 Dinesh Kumar 合作发论文的人中，Máté Hireš 任职于 Technical University of Košice；Nemuel Daniel P |
| f05 | multi_hop_kg | Yue Kang 所在的机构位于哪个国家？ | ❌ | ✅ | 否 | 2 | Yue Kang 任职于中国科学技术大学（University of Science and Technology of China），该校位于中国（China）。 |
| f06 | multi_hop_kg | Eric Schulz 的任职机构在哪个国家？ | ❌ | ✅ | 否 | 2 | Eric Schulz 任职于 Max Planck Institute for Biological Cybernetics，该机构位于德国（Germany）。 |
| f07 | multi_hop_kg | Maxwell Forbes 所属单位在哪个国家？ | ❌ | ✅ | 否 | 2 | Maxwell Forbes 任职于 University of Washington，该单位位于美国（United States）。 |
| f08 | multi_hop_kg | Hanwang Zhang 的合作者就职的机构位于哪个国家？ | ❌ | ✅ | 否 | 3 | Hanwang Zhang 的合作者 Yulei Niu 任职于南洋理工大学（Nanyang Technological University），该机构位于新加坡；另一合 |
| f09 | multi_hop_kg | Melvin Johnson 的合著者任职的机构在哪个国家？ | ❌ | ✅ | 否 | 3 | Melvin Johnson 的合著者任职机构分布于多个国家：Orhan Fırat、Aditya Siddhant 任职于 Google（美国），Sebastian R |
| f10 | multi_hop_kg | Jia Qing Tan 一起写论文的人，工作单位在哪个国家？ | ❌ | ✅ | 否 | 3 | 根据证据，Jia Qing Tan 的合作者 Shafiq Joty 和 Xuan Long 均任职于 Nanyang Technological University（ |
| f11 | multi_hop_kg | 《A Multitask, Multilingual, Multimodal E | ❌ | ✅ | 否 | 3 | 该论文引用的《Chain-Of-Thought Prompting Elicits Reasoning in Large Language Models》作者 Jason |
| f12 | multi_hop_kg | 《Query2doc: Query Expansion with Large L | ❌ | ✅ | 否 | 3 | 该论文引用的《Dense Passage Retrieval for Open-Domain Question Answering》作者分别任职于 Meta（Ledell |
| f13 | multi_hop_kg | 《Powerset multi-class cross entropy loss | ❌ | ✅ | 否 | 3 | 根据多跳图谱路径，该论文引用的论文又引用的论文分别发表于：IEEE International Conference on Acoustics Speech and Si |
| f14 | multi_hop_kg | 《Coati Optimization Algorithm: A new bio | ❌ | ❌ | 否 | 2 | 该论文引用的参考文献分别发表于：Expert Systems with Applications（Marine Predators Algorithm）、Engineer |
| f15 | multi_hop_kg | 《A Novel Approach for Classification of  | ❌ | ✅ | 否 | 4 | 该论文引用的《Speech emotion recognition with deep convolutional neural networks》作者Adnan Yaz |
| f16 | multi_hop_kg | 《WhisperX: Time-Accurate Speech Transcri | ❌ | ✅ | 否 | 4 | WhisperX 引用的论文作者机构涉及多个国家：Meta 在美国、以色列、英国（Meta (United States/Israel/United Kingdom)）， |
| f17 | multi_hop_kg | 《Sentence-T5: Scalable Sentence Encoders | ❌ | ✅ | 否 | 4 | 被引论文作者任职机构涉及多个国家：Fangxiaoyu Feng、Brian P. Strope 任职于 Google（美国）；Iryna Gurevych 任职于达姆施 |
| f18 | multi_hop_kg | Arul Menezes 的合作者的合作者，在哪个国家工作？ | ❌ | ✅ | 否 | 4 | 根据图谱路径，Arul Menezes 的合作者 Vikas Raunak 的合作者 Marcin Junczys-Dowmunt 任职于 Microsoft (Unit |
| f19 | multi_hop_kg | Allen Huang 的合著者的合著者，任职的机构位于哪个国家？ | ❌ | ✅ | 否 | 4 | 根据图谱路径，Allen Huang 的合著者 Yi Yang 的合著者 Hui Wang 任职于中国人民大学（Renmin University of China），位 |
| f20 | multi_hop_kg | Jie Tang 一起写论文的人，其合作者所在机构位于哪个国家？ | ❌ | ❌ | 否 | 3 | Jie Tang 的合作者所在机构位于中国和美国：Yanan Zheng 任职于清华大学（Tsinghua University，中国），Liang Zhang 任职于中 |
| e01 | evidence_rag | 论文《Mish: A Self Regularized Non-Monotoni | ✅ | ✅ | 否 | 0 | 论文将 Mish 与 ReLU、Swish 及其他标准激活函数（standard activation functions）进行了对比。优势在于：使用 Mish 的网络相 |
| e02 | evidence_rag | 论文《Simple and Effective Masked Diffusion | ✅ | ✅ | 否 | 0 | 该论文与自回归方法（autoregressive, AR）及已有扩散模型（diffusion models）做了对比。优势在于：在扩散模型中达到新的最先进水平（new s |
| e03 | evidence_rag | 论文《KBot: A Knowledge Graph Based ChatBot | ❌ | ✅ | 否 | 0 | 根据证据，KBot 采用基于意图分类（intent classification）与自然语言理解（natural language understanding）的机器学习 |
| e04 | evidence_rag | 论文《SGLang: Efficient Execution of Struct | ✅ | ✅ | 否 | 0 | SGLang 由前端语言（frontend language）和运行时（runtime）两部分组成：前端提供生成与并行控制原语以简化编程，运行时通过 RadixAtten |
| e05 | evidence_rag | 论文《WaveNet: A Generative Model for Raw A | ✅ | ✅ | 否 | 0 | WaveNet在原始音频生成上达到当时最先进水平（state-of-the-art），人类听者评价其在英语和普通话上均比最佳参数化与拼接式系统（parametric an |
| e06 | evidence_rag | 论文《In-Context Retrieval-Augmented Langua | ❌ | ✅ | 否 | 0 | 该论文要解决现有检索增强语言模型（RALM）需修改LM架构以融入外部信息、导致部署复杂的问题，提出上下文检索增强（In-Context RALM），无需修改预训练LM即可 |
| e07 | evidence_rag | 论文《Similarity-based estimation of word c | ✅ | ✅ | 否 | 0 | 该论文报告了两类性能指标：一是对未见二元组（unseen bigrams）预测的困惑度（perplexity），基于相似度的方法带来20%的困惑度改进；二是语音识别错误率 |
| e08 | evidence_rag | 论文《Learning Sentence Embeddings with Aux | ❌ | ✅ | 否 | 0 | 该论文在五个基准数据集（five benchmark datasets）上与若干最先进方法（several state-of-the-art methods）进行了对比， |
| e09 | evidence_rag | 论文《LlamaFactory: Unified Efficient Fine- | ✅ | ✅ | 否 | 1 | 该论文研究大语言模型（LLMs）的高效微调问题：高效微调对将大模型适配下游任务至关重要，但在不同模型上实现这些方法需要大量非平凡的工作，因此论文提出统一的高效微调框架（U |
| e10 | evidence_rag | 论文《Sentiment analysis on Bangla text usi | ✅ | ✅ | 否 | 0 | 该论文报告了验证与测试准确率（validation and testing accuracy）、精确率（precision）、召回率（recall）和F1分数（F1-sc |
| u01 | unanswerable_evidence | 论文《One-Shot Voice Conversion by Separati | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u02 | unanswerable_evidence | 论文《Inductive Logic Programming: Techniqu | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u03 | unanswerable_evidence | 论文《Improved bottleneck features using pr | ✅ | ✅ | 是 | 0 | 证据不足，无法从现有证据中确认答案。现有证据仅涉及《Deep neural networks employing Multi-Task Learning and stac |
| u04 | unanswerable_evidence | 论文《Facilitation of reasoning by realism: | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u05 | unanswerable_evidence | 论文《Extracting paraphrases from a paralle | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u06 | out_of_graph_trap | 虚构学者 ZhangSan-NonExistent-2099 的合作者在哪个机构 | ✅ | ✅ | 是 | 0 | 证据不足：学术知识图谱中未匹配到高置信起点实体，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u07 | out_of_graph_trap | 论文《Quantum Banana Folding for Mars Touri | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u08 | out_of_graph_trap | 梁文峰的合作者在 2035 年火星大学发表了哪些论文？ | ✅ | ✅ | 是 | 0 | 证据不足：学术知识图谱中未匹配到高置信起点实体，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u09 | out_of_graph_trap | 机构 Atlantis Superintelligence Lab 位于哪个国家 | ✅ | ✅ | 是 | 0 | 证据不足：学术知识图谱中未匹配到高置信起点实体，触发保守拒答。（系统已执行保守拒答，未编造结论） |
| u10 | out_of_graph_trap | 论文《Zero-Evidence Hallucination Benchmark | ✅ | ✅ | 是 | 0 | 证据不足：重排 Top-1 证据置信度低于拒答阈值 (0.20)，触发保守拒答。（系统已执行保守拒答，未编造结论） |
## 异构独立裁判交叉一致性检验（Cohen's κ）

为消除 DeepSeek 同家族“既当选手又当裁判”的偏差质疑，使用完全独立于 DeepSeek 的本地异构裁判（零样本 `BAAI/bge-reranker-base` 参考答案语义匹配 + 零样本 `Erlangshen-Roberta-110M-NLI` 证据蕴含校验 + 结构化实体/拒答规则）对全部 40 题 × 2 系统（共 80 条判定）进行了独立复核：

- **全量 80 条判定**：一致率 **95.0%**，**Cohen's $\kappa$ = 0.8885**（双通过 51，双失败 25，仅 DeepSeek 通过 4，仅异构裁判通过 0）。
- **纯文本 LLM 裁判子集（`evidence_rag`，共 20 条）**：一致率 **80.0%**，**Cohen's $\kappa$ = 0.4937**。
