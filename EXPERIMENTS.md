# v4 实验定义与代码对应

本工程实现 v4.1 的独立参数、无图主线，并提供单轮预测图扩展。研究结论需要服务器上的完整开发和五折多种子结果。

## 概率接口

方向任务的专家输出顺序为 `[NONE, E1_TO_E2, E2_TO_E1]`，存在性任务为 `[NONE, CAUSAL]`。

两种任务的 prompt 首行均为 `Task: Identify the causal relation between E1 and E2.`，后接换行。

专家训练对真实类别概率 `p_t` 计算 Focal Loss `-α_t * (1 - p_t)^2 * log(p_t)`，按预测目标取平均。`model.focal_alpha` 按任务标签顺序指定各类 α，缺省时各类 α 都是 1。`bert_mlm` 在查询 MASK 位置对任务的关系 token 归一化。`bert_cls` 对两个事件正文的 hidden states 分别取均值，拼接后经 MLP 分类，支持不连续和重叠 span。

`configs/roberta_mlm_r2_evidence_direction_joint_focal.yaml` 用三分类 Focal 加 `existence_focal_weight` 倍的存在性 Focal 训练方向专家和 G1/G3 的融合分类。存在性概率为两个方向的概率之和，两个因果类共用 α。该配置的无因果与因果 α 分别为 0.25 和 0.75，存在性损失系数为 0.5。用 `scripts/create_config.py --existence-focal-weight` 为专家和门控同时设置系数并生成新的实验 ID。系数为 0 时使用单项 Focal。`decode --mode existence --threshold 0.5` 可从同一份三类预测评估存在性和方向。

`bart_relation` 对固定单槽位预测关系 token。`bart_slots` 使用固定 decoder 模板 `In this context, <SLOT> causes <SLOT>.`，手工按 BART 约定右移。不同 gold 使用完全相同的 decoder 输入。

| 标签 | 原因槽位 | 结果槽位 |
| --- | --- | --- |
| NONE | `<None>` | `<None>` |
| E1_TO_E2 | `<E1>` | `<E2>` |
| E2_TO_E1 | `<E2>` | `<E1>` |

方向任务的槽位主损失是两个位置完整词表 Focal Loss 的平均，两个位置共用真实关系类别的 α。每个合法组合的分数是两个目标 token 的词表对数概率之和，在三个组合上做 softmax 得到关系分布。`slot_relation_weight` 控制附加的关系 Focal Loss，默认 0。存在性任务将两个方向边缘化后计算二分类 Focal Loss。专家温度默认 1。

## 规则和检索

`features.py` 使用 ESC 原始句界。主规则检查因果谓词的主语/补语、原因从句或介词范围，以及紧邻句的结果标记。as/since/so 仅记录歧义命中；范围未解决时路由到无线索分支并保存 unresolved。规则是可审核的保守代理，否定不取消显式线索。

`retrieval.py` 保存训练对的标签、demo_cell、主题、句距、依存路径、提及相似度、审核状态和单位向量。查询编码没有 gold。检索排除同文档，在固定库和各标签子池中选择。配额不足时减少数量并记录缺失，不跨四库借例。

R3 的结构路从正标签全池召回跨主题候选，与语义路合并后按结构等级、MPNet 相似度、稳定 ID 排序。等级由连接词组别、句距桶和非空依存路径匹配组成，不用查询方向或 gold 拓扑。topic_id 不同不自动证明语义领域不同。

默认三类各选一个 demo，由样本 ID 和固定种子打乱位置；2-demo 的正方向也由无 gold 种子规则决定。只有 D 在训练和推理中都使用 demo；C 增加文档句子，S 使用目标句，M 仅用事件表面形式。

## D 分库与 C 全文证据对照

`rules.partition: repeated_mention` 用全文句序与事件短语复现划分 D 专家。同句进入 D1。跨句且任一事件短语在另一事件的目标句复现，进入 D2。其余事件对按句距 1–3 和 ≥4 分别进入 D3 与 D4。复现按连续完整词匹配并忽略大小写。训练查询和同库 demo 用同一条规则。默认分库为 `connective`，原来的 `rules.mode` 继续控制线索和句法特征。

`input.c_context: evidence` 按 ESC 原始句界保留目标整句。同句事件对保留一句，跨句事件对保留两句。每个事件的检索锚点由事件文本和所在整句组成。对其余原文句子，任一事件的 `0.85 × MPNet 余弦 + 0.15 × 完整短语匹配` 达到 0.33 即入围。按两端得分的 `0.6 × 较高分 + 0.4 × 较低分` 排序，优先为尚未覆盖的事件选句。无入围句时，跨句查询补充目标之间的句子，同句查询补充最近的邻句。

目标整句优先占用输入预算，剩余预算用于额外证据。目标整句超出预算时才裁剪，优先保留两个事件的全部标记 token。保留的目标句和证据句按原文顺序输入 C。默认模式 `window` 使用原上下文裁剪。

`audit-rules` 输出完整外层训练集每库的原始三类计数。C 的 `coverage.context_evidence` 记录入围句、两端得分、实际保留与超预算的句子及回退方式，并通过 `target_clauses_truncated` 记录目标句是否因超预算而裁剪。结果的 `input_diagnostics.c_context` 汇总 token 数、回退频率和输入预处理计时。计时包括选择与打包，记录本批新编码文本数，供区分是否命中 MPNet 向量缓存。

使用 `configs/roberta_mlm_r2_evidence_direction.yaml` 和 `configs/roberta_mlm_r2_evidence_existence.yaml` 运行正式对照。四组共享划分与训练设置，分别运行旧基线、仅 D 分库、仅 C 证据和两项同时启用。每组使用独立实验 ID。

```bash
python -m mode_eci --config configs/roberta_mlm_r2_evidence_direction.yaml --fold 0 audit-rules
python scripts/run_evidence_comparison.py --config configs/roberta_mlm_r2_evidence_direction.yaml --seed 3407 --fold 0 --stage development --output runs/d_c_direction_full_sentence_3407
python scripts/run_evidence_comparison.py --config configs/roberta_mlm_r2_evidence_existence.yaml --seed 3407 --fold 0 --stage development --output runs/d_c_existence_full_sentence_3407
```

每个任务的 `dev.json` 汇总 D、C、等权和 G3 的 F1、存在性 AP、句距 ≥4 的召回率及文档级配对 F1 差值区间。开发完成并冻结定义后，使用相同的参数和输出目录运行 `--stage test`。测试阶段读取已训练权重。`scripts/create_config.py` 的 `--partition` 和 `--c-context` 可独立设置分库与证据模式。

## 通用 demo 专家预训练

`model.demo_pretraining: true` 在每个 scope 中增加一个训练阶段 `experts/D_all`。它使用该 scope 的全部训练查询；每条查询仍按自身的 D1–D4 类型从相应训练库检索，模板、demo 清单及监督标签与专门化阶段一致。D_all 按全部开发查询的任务 F1、再按 NLL 选择 checkpoint。随后 D1–D4 分别加载同一 scope 的最佳 D_all 参数，只在所属类别查询上继续微调。若开发集没有该分支的同类查询，则用全部开发查询选 checkpoint。优化器和学习率调度在微调前重新初始化。

D_all 仅用于初始化，不加入门控或最终融合。C/S/M 的训练方式由原有设置决定。未开启此选项的配置沿用原流程；`model.warmup` 是独立的 S 预热开关，同时开启时 D 分支优先使用 D_all。D_all 自身此时可从 S 初始化。

若某个 D 分支在当前 scope 无训练查询，则保留该 scope 的 D_all 参数，训练记录明确标注 `training_mode: initialized_only`、`training_samples: 0` 和 `epochs_run: 0`，不宣称完成该分支微调。其余有样本分支正常训练。当前 scope 规则在真实 ESC 数据上未产生 D3 查询，因此本机实验会采用此处理。

每个内部折独立训练 D_all，且不使用内部留出或测试文档；最终 scope 使用完整外层训练集。三内部折、七专家的系统增加四个 D_all 阶段，共 32 个专家训练任务。各阶段记录训练 pair IDs、类别计数及初始化 checkpoint 指纹，支持完成阶段复用。

本机完整运行配置为 `configs/roberta_mlm_dall_seed3407_gpu.yaml`。该配置启用 D_all，并为 8GB GPU 使用 BF16 和 `4 × 8` 有效 batch 32。数据不抽样，最多训练 15 轮，验证指标连续 5 轮无改善时早停。`scripts/run_demo_pretraining.py` 强制离线复用缓存权重，先完成最终 D_all→D1–D4 和 dev/test 独立评测，写入 `demo_results.json`；随后完成其余最终专家、三组 OOF、G3 门控、dev/test 的 D/equal/learned 评测及训练来源审核。独立评测也可用 `scripts/evaluate_demo_specialists.py` 运行。一个外层折的结果不能当作五折结果。

## 门控和交叉拟合

门控只输入目标句、事件标记、demo_cell 和句距。分支 logits 经活跃 mask 和 softmax 后，线性加权各专家的关系分布。默认使用全部活跃分支。

专家预测概率最大的类别与真实标签一致时，该专家进入正确集合，这也适用于标签为 NONE 的样本。教师目标在正确集合中对真实类别概率计算 `softmax(q_gold / teacher_temperature)`，其余专家的目标权重为零。G2 训练仅使用有正确专家的样本。G3 在所有专家均预测错误的样本上仅计算融合损失。覆盖率按真实类别报告。

默认门控编码器为 `FacebookAI/roberta-base`。G1 用融合分布中真实关系类别的概率计算 Focal Loss（γ=2）。`gate.focal_alpha` 可按任务标签顺序指定各类 α，缺省时各类 α 都是 1。G2 用交叉熵拟合正确专家上的教师分布。G3 在 G1 的损失上加入按 `teacher_weight` 加权的教师交叉熵。门控训练使用冻结的专家预测，未激活分支的权重为零。

外层训练文档尽量平衡正例数、候选数和主题，分三个内部组。每个组的专家、S 预热和索引只能使用其他组。专家 checkpoint 用固定开发集选择。内部留出 gold 仅在预测生成后用于门控监督。门控按文档将折外记录分为训练集和验证集，并直接使用验证集选出的 checkpoint 做推理。最终专家另外用完整外层训练文档训练。

## 产物

```text
artifacts/<experiment_id>/seed_<seed>/fold_<fold>/
  manifest.json                 配置、代码、数据、模型和划分指纹
  features.jsonl                无 gold 的规则结果
  rule_audit.csv                训练侧规则审核
  inner-0/                      其他内部组结构相同
    index/                      当前训练文档的索引和审核 CSV
    retrieval/                  固定 demo 清单
    experts/<branch>/           history、来源、训练状态、checkpoint
    predictions/held/           无 gold 的折外专家记录
  oof/                          拼接记录和来源文档边界
  final/                        完整外层训练专家与索引
  gates/<objective>_<hash>/      门控验证历史、最佳 checkpoint、教师目标和覆盖率
  results/                      逐条预测和评测
  graph_seed/                   G 扩展的嵌套无图种子实验
```

评测按全部（`overall`）、句内（`intra`）和跨句（`cross`）分别统计 F1。`direction` 对两个因果类做 micro P/R/F1，方向反转同时计 1 个 FP 和 1 个 FN。`direction_fp_only` 中方向反转只计 1 个 FP，只有预测成 `NONE` 的正例计 FN。`existence` 将两个因果方向合并为同一个正类。无正例子集 F1 为 `null`。跨种子汇总在 `pooled_f1` 中给出两个方向口径的均值和标准差。概率诊断含 NLL、三类 Brier、存在性 AP 和可靠性分箱。日志保存原始关系 logits 或槽位概率、组合分数、实际输入、裁剪、示例和权重。

方向任务的 `predict` 在各组报告的 `threshold_decoding` 中记录求和阈值、存在性与严格方向的 P/R/F1，以及两项 F1 的均值 `mean_f1`。`summarize` 依据各折记录的阈值计算同口径的合并结果。`configs/roberta_mlm_r2_evidence_direction_joint_focal_dcs_threshold.yaml` 使用 D1–D4、C、S，并通过 `existence_threshold: 0.5` 以相同规则解码 dev，按两项 F1 的均值选最佳轮次。均值相同时依次比较严格方向 F1（越高越好）和三分类 NLL（越低越好）。省略阈值的配置使用三类 argmax 方向 F1 选模，预测报告的求和阈值默认 0.5。

## 可选实验边界

已提供 BART large、独立温度校准、原论文判决和单轮预测图。共享 backbone、自由解释生成、自然词组 verbalizer、多轮图更新、GNN 编码和额外主题外划分仍是后续研究项，不参与默认主线。

图专家 G 需要训练集和开发集都含有可用的预测图证据。任一集合缺少这类证据时，将该 scope 的 G 标记为不可用。

温度工具使用独立校准组和同一冻结专家，检查文档隔离；未自动并入主流程每个内部组。不要把校准分布与 T=1 训练的门控混用。若增加 RoBERTa 公平对照，应把其 tokenizer 加入所有被比较配置的共同 tokenizer 列表。

接口依据：[BART](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/bart)、[BERT](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/bert)、[SentenceTransformer](https://sbert.net/docs/package_reference/sentence_transformer/model.html)。新增的组合归一化和教师监督按方案书单列，不称为参考论文原式。
