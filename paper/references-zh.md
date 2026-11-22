# D2 论文引用文献与来源

论文题目为《有限预算下大模型仇恨言论审核的父帖复审策略与错误权衡》。核验日期为 **2026 年 11 月 22 日**。下列 15 项与稿件参考文献对应。会议论文使用正式论文集页面，模型技术报告标明 arXiv。用于实验的数据版本、模型权重和论文模板另列。

英文稿题目为 *Using Parent Comments to Review LLM Hate Speech Decisions: Strategies and Error Trade-offs under a Fixed Budget*。

## 论文与技术报告

| 文献 | 发表信息与标识 | 在 D2 论文中的用途 | 官方来源 |
| --- | --- | --- | --- |
| Yuksel, Dementieva & Fraser. *Uncertainty Quantification to Improve the Reliability of LLM-Based Hate Speech Detection* | NLP4PI 2026，页 544–574。DOI `10.18653/2026.nlp4pi-1.41` | 写作结构参照，也是不确定性筛选后追加信息的直接相关工作。其追加信息为角色或标注示例，D2 追加的是直接父帖。 | [ACL Anthology](https://aclanthology.org/2026.nlp4pi-1.41/) · [正式 PDF](https://aclanthology.org/2026.nlp4pi-1.41.pdf) |
| Yu, Blanco & Hong. *Hate Speech and Counter Speech Detection: Conversational Context Does Matter* | NAACL 2022，页 5918–5930。DOI `10.18653/v1/2022.naacl-main.433` | Gold 的数据与会话设定出处，也提供仇恨、反驳、中性的标签口径。 | [ACL Anthology](https://aclanthology.org/2022.naacl-main.433/) |
| Vidgen et al. *Introducing CAD: the Contextual Abuse Dataset* | NAACL 2021，页 2289–2303。DOI `10.18653/v1/2021.naacl-main.182` | CAD 数据出处，支撑对会话中的身份攻击、反驳和中性标签的说明。 | [ACL Anthology](https://aclanthology.org/2021.naacl-main.182/) |
| Chang et al. *ConvoKit: A Toolkit for the Analysis of Conversations* | SIGDIAL 2020，页 57–60。DOI `10.18653/v1/2020.sigdial-1.8` | CAD 的 Cornell ConvoKit 分发与会话结构。 | [ACL Anthology](https://aclanthology.org/2020.sigdial-1.8/) |
| Pavlopoulos et al. *Toxicity Detection: Does Context Really Matter?* | ACL 2020，页 4296–4305。DOI `10.18653/v1/2020.acl-main.396` | 区分上下文对人工判断的影响与对模型分类性能的影响。 | [ACL Anthology](https://aclanthology.org/2020.acl-main.396/) |
| Xenos, Pavlopoulos & Androutsopoulos. *Context Sensitivity Estimation in Toxicity Detection* | WOAH 2021，页 140–145。DOI `10.18653/v1/2021.woah-1.15` | 用有无上下文的人类标注差异研究上下文敏感性。D2 使用固定参考标签，评价模型的改判方向。 | [ACL Anthology](https://aclanthology.org/2021.woah-1.15/) |
| Sap et al. *Annotators with Attitudes: How Annotator Beliefs And Identities Bias Toxic Language Detection* | NAACL 2022，页 5884–5906。DOI `10.18653/v1/2022.naacl-main.431` | 说明审核基准标签受标注者身份和观点影响，支持局限性解释。 | [ACL Anthology](https://aclanthology.org/2022.naacl-main.431/) |
| Bassignana, Basile & Patti. *Hurtlex: A Multilingual Lexicon of Words to Hurt* | CLiC-it 2018，ACL Anthology 编号 `2018.clicit-1.11` | 错配父帖匹配的词汇指标和 Qwen 遮蔽对照的词表出处。 | [ACL Anthology](https://aclanthology.org/2018.clicit-1.11/) |
| Geifman & El-Yaniv. *Selective Classification for Deep Neural Networks* | NeurIPS 2017，*Advances in Neural Information Processing Systems*，第 30 卷 | 选择性分类的风险与覆盖率背景。 | [NeurIPS 官方论文集](https://proceedings.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) |
| Mozannar & Sontag. *Consistent Estimators for Learning to Defer to an Expert* | ICML 2020，PMLR 119，页 7076–7087 | 学习何时转交下游专家的比较线索。D2 的第二阶段是同模型加父帖。 | [PMLR 官方论文页](https://proceedings.mlr.press/v119/mozannar20b.html) |
| Chen, Zaharia & Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* | *Transactions on Machine Learning Research*，2024 年 12 月 | 条件分配推理开销和模型级联的相关工作。 | [期刊录用记录](https://openreview.net/forum?id=cSimKw5p6R) · [作者托管的期刊版](https://lchen001.github.io/papers/2024_FrugalGPT_TMLR.pdf) |
| Yang et al. *Qwen2.5 Technical Report* | arXiv 技术报告，`2412.15115`，首次提交于 2024 年 | Qwen2.5 模型家族出处。 | [arXiv](https://arxiv.org/abs/2412.15115) |
| Liu et al. *Ministral 3* | arXiv 技术报告，`2601.08584`，2026 年 | Ministral 3 模型家族出处。 | [arXiv](https://arxiv.org/abs/2601.08584) |
| Team Olmo. *Olmo 3* | arXiv 技术报告，`2512.13961`，首次提交于 2025 年 | Olmo 3 模型家族出处。 | [arXiv](https://arxiv.org/abs/2512.13961) |
| Gemma Team. *Gemma 4 Technical Report* | arXiv 技术报告，`2607.02770`，2026 年 | 第四轮复验所用 Gemma 4 模型家族出处。 | [arXiv](https://arxiv.org/abs/2607.02770) |

## 实验资源与排版模板

- Gold 数据使用作者仓库的固定版本 `5ffc513a5d57bb52044dcd97f654148f26e651fc` 下的 `data/gold`。 [Gold 发布仓库与版本](https://github.com/xinchenyu/counter_context/tree/5ffc513a5d57bb52044dcd97f654148f26e651fc/data/gold)
- CAD 使用 Cornell ConvoKit 的 Contextual Abuse Dataset 发行包。论文另列本研究对标签、目标和父帖的筛选口径。 [Cornell 数据文档](https://convokit.cornell.edu/documentation/cad.html)
- 四个 checkpoint 由模型发布者提供。 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) · [Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) · [Gemma 4 E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- 稿件使用 ACL 官方双栏 LaTeX 模板的匿名审稿模式。样式文件取自提交 `d5adc823ff0f80f98c80405ca0ab66c68e684409`。 [ACL 样式文件](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) · [ACLPUB 排版规范](https://acl-org.github.io/ACLPUB/formatting.html)

稿件的同行研究引用来自上表。数值结果来自 D2 的配对评分和折外回放，正文图表按实验归档复算。阶段、样本量和数值审计见本工作区的正式实验报告。

## 可编辑稿件

源码包内的 `main.tex` 是主文件，`references.bib` 是对应的 BibTeX。可将整包上传到 Overleaf，选择 `main.tex` 为主文档。当前稿件按匿名审稿版排印，署名和机构待作者确定。
