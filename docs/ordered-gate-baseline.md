# Qwen3-1.7B Ordered-Decay 实现草稿

**2026-12-01 代码同步状态：未经 GPU 验证。** 用户要求先讨论初始化；两个 smoke 均已在排队阶段确认 Stopped，没有执行训练，也没有提交正式 ordered-gate 训练。以下17槽及 p=0.95→0.75 是当前代码中的旧初值，不能视为最终实验决定。后续讨论的16槽、首块硬锁、最后 bias=0.25 尚未写入实现；本次 Git 同步保留现状。

用户在 2026-12-01 同意先建立可与论文比较的一组 ordered gate 基线。深度外推本轮不作为验收项。实现位于独立 DHW 工作树，分支 `codex/ordered-decay-gate`；现有 Huginn/Ouro 作业源码没有改动。`ordered-gate-inherited-source.json` 记录从现有、未提交的基线实现继承的代码哈希；相对 Git HEAD 的全部差异不应都归于本次门控实现。

## 模型与初始化

- 基座：Qwen3-1.7B-Base；prelude `[0,7)`、core `[7,21)`、coda `[21,28)`；core 跑 3 次，共 56 个 decoder 调用。
- core 使用原生 Qwen3 decoder。没有 AttnRes，没有 Huginn injection；仅增加一个跨轮共享的门，共 110,610 个参数。
- 每个 token 的三路输入为无仿射 FP32 RMSNorm 后的 `[x0, x_previous, h_candidate]`，拼接成 6144 维。16 个 chunk，每块 128 维。
- `W_p=0`；目标初始 `p_c = 0.95 - 0.20*c/15`。令 `q_0=0.05`、`q_1...q_15=0.20/15`、`q_16=0.75`，以 `b_p=log(q)` 初始化 17 槽 softmax；exclusive reverse cumsum 恢复目标 p。
- `W_beta=0, b_beta=0`，故初始每个 token 的 `beta=0.5`。这是不饱和的首跑工程选择，没有声称最优，也不把 Sudoku 的拟合值视为语言模型依据。
- r 没有独立可学习参数或持久初值。第一轮 `r1=p1, x1=h1`，后续 `r_k=p_k+beta_k*r_previous*(1-p_k)`；`x_k=r_k*x_previous+(1-r_k)*h_k`。

| 量 | 首 chunk | 末 chunk |
| --- | ---: | ---: |
| p / r1 | 0.95000000 | 0.75000000 |
| r2 | 0.97375000 | 0.84375000 |
| r3 | 0.97434375 | 0.85546875 |

这里只给出可计算的初始门值；K=3 的输出与基座接近程度需实测。只有 K=1 的结构保证与基座等价。

门参数、投影、归一化、softmax、cumsum、beta、累计 r 和混合都为 FP32；混合后的 x cast 回 candidate dtype。FSDP2 给门单独的 FP32 policy，并关闭该 unit 的输入 dtype 转换；decoder 保持原 BF16 policy。保存为混合 dtype checkpoint，避免将门参数先量化再升回 FP32。MiniSGL decoder 使用 FP16，门参数及运算保持 FP32。

消融接口仅预留，本轮不提交：ordered/unordered/scalar 与 token_dynamic/global_scalar/fixed_zero/fixed_one。`fixed_one` 表示 NoDecay；`fixed_zero` 表示 NoAccumulation。unordered 使用同一初始 p 曲线，scalar 使用其均值 0.85；后续比较应披露 scalar 无法匹配全部逐块初值。

## 训练和评测口径

训练配置：`configs/ordered_decay_2x.yaml`。

8B teacher 的既有 16k packed SFT 数据；seed42；8 GPU，每卡 batch1、GA2、global16；实际 12,000 optimizer updates。LR3e-5，360 步 warmup，cosine 至3e-6；AdamW beta0.9/0.95，矩阵 weight decay0.01、向量及 bias0，clip1；gradient checkpointing。仅最终轮回复 token CE，按全局 labelled token 数归一化。

每1,000步保存并只保留最近一个完整 checkpoint，新档完整发布后删除旧档。取消4,000步中测；最终12,000步使用既有全量5数学+2代码评测，保留冻结 sampling、repeat、judge 和 case count。所有新 inputs、controller、日志、checkpoint、结果写 DHW。已有模型、数据和环境可从 plm-shared 只读使用。

这对齐的是论文的训练/评测 recipe；新门结构本身是新实验。MiniSGL FP16 与已有 BF16 官方参考测评之间的精度差异须披露。官方 SFT 若只是引用论文表格，须标明 reported，不冒充本地重测。

每100步和首步记录：每轮所有16块的 p/r mean/std、beta mean/std、实际相对状态更新幅度、门梯度范数。初始 p/r 不随内容改变；投影权重更新后才有内容依赖。

## 当前验证

短验证作业 `lr-261201110305-ogsmoke2`：

`/plm-dhw/zhangleheng/LoopRes/exp/tests/261201-110305_ordered-decay-gate-eight-gpu-twenty-step-and-minisgl-validation-v2`

冻结单节点8GPU/64CPU/512GiB、原 reserved 队列 priority1、原镜像及共享挂载。先跑 CPU 回归测试，再执行相同12k学习率计划的20步八卡训练，保存完整模型/optimizer/RNG 后以独立 FP32 HF full-forward 与 cached generate 为数值参考，验证 MiniSGL FP16 prefill、48个固定前缀缓存解码位置、CUDA graph 和不同输出长度请求周转。数值阈值在提交前冻结为 top20 logit 平均误差0.08、最大0.5、近似并列 top token 的参考 margin0.25。

作业是否通过由 `outputs/ordered-gate-validation.json`、`exit.json`、`SUCCESS` 与 exact scheduler 状态共同判定；提交不等于通过。本轮没有提交正式12k长训。

旧作业 `lr-261201105612-ogsmoke` 在未分配执行前已确认 Stopped，未运行训练。v2 固定 save/load 测试的同一 eager attention 后端，以 FP64 moments 统计门分布，并补最终 smoke-step 日志；门数学、初始化、训练超参及资源保持不变。
