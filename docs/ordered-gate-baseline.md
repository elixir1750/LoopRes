# Qwen3-1.7B Ordered-Decay：16槽、第一块锁住

2026-12-01（Asia/Hong_Kong）：用户明确要求实现并推送16槽版本，**暂不提交实验**。当前实现与配置已采用下述规格；尚未运行该版本的模型单元测试、GPU smoke、训练或评测，不把静态检查视作运行验证。

## 模型与初始化

- 基座：Qwen3-1.7B-Base；prelude `[0,7)`、core `[7,21)`、coda `[21,28)`；core跑3次，共56个decoder调用。
- core使用标准Qwen3 decoder。门参数跨轮共享，默认16个chunk、每块128维；三路无仿射FP32 RMSNorm后的 `[x0, x_previous, h_candidate]` 拼接成6144维。
- `W_p=0`，`b_p=[0,0,...,0,0.25]`，共16项；投影输出也是16维。配置为 `gate_layout: inclusive_locked_first`、`p_bias_init_last: 0.25`。
- `q=softmax(W_p*u+b_p)`；`p_c=sum(q_j, j=c...15)`，采用包含当前槽位的反向累加。`q_j`可解释为保留前`j+1`块的软权重，没有“保留0块”的额外槽位。
- 第一块`p_0`在HF和MiniSGL中都显式设为精确的`1.0`；其余块对FP32累计舍入做[0,1]边界保护。
- `W_beta=0, b_beta=0`，初始每个token的`beta=0.5`，之后可学习且随token变化。门总参数量为104,465（D=2048、C=16、token_dynamic）。
- 第一轮`r1=p1, x1=h1`；后续`r_k=p_k+beta_k*r_previous*(1-p_k)`，`x_k=r_k*x_previous+(1-r_k)*h_k`。r不作为独立参数，也不跨token或请求保存。

因为`p_{k,0}=1`，当前公式保证每轮`r_{k,0}=1`。第一块始终保留第一次core的输出，beta不会解开它；这不冻结模型参数，也不约束coda的输出。

初始softmax概率：前15项各约0.0614098771，最后一项约0.0788518431。初始保留率为：

| chunk | p / r1 | r2 | r3 |
| --- | ---: | ---: | ---: |
| 0 | 1.00000000 | 1.00000000 | 1.00000000 |
| 1 | 0.93859012 | 0.96740947 | 0.96829437 |
| 4 | 0.75436049 | 0.84701086 | 0.85839016 |
| 8 | 0.50872098 | 0.63368296 | 0.66437855 |
| 12 | 0.26308147 | 0.36001628 | 0.39573281 |
| 15 | 0.07885184 | 0.11516896 | 0.13189568 |

这是初始化的解析结果，不是训练测量。K=1结构上与基座等价；K=3的loss、稳定性、显存和速度仍待计算节点验证。初始阶梯由结构和偏置预设，必须比较训练前后及内容方差，才能判断模型学到了什么。

## 数值与存取

门参数、投影、归一化、softmax、cumsum、beta、累计r与混合均为FP32，混合后的x转换回candidate dtype。FSDP2为门使用单独FP32 policy并关闭该unit输入转换；decoder维持BF16训练。MiniSGL decoder使用FP16，门维持FP32。HF和MiniSGL共同使用相同的16槽布局标记。

该版本与此前17槽草稿不兼容。旧的`p_init_first`/`p_init_last`配置明确报错；旧17行投影不做静默截断或迁移。已有8B配置需删除这两个旧字段，改用上面的`gate_layout`及`p_bias_init_last`，具体层区间仍按8B基座重新确定。

unordered/scalar和其他beta模式仅预留接口，本轮不提交：它们的投影也采用零权重、除最后bias=0.25外其余bias=0；经过sigmoid得到初值，只有ordered模式具备首块硬锁。它们不保证匹配ordered的初始保留率，正式做消融前需单独确定比较口径。`fixed_one`表示NoDecay，`fixed_zero`表示NoAccumulation。

## 保留的训练和评测口径

训练配置：`configs/ordered_decay_2x.yaml`。8B teacher的既有16k packed SFT数据；seed42；8GPU、每卡batch1、GA2、global16，目标12,000次实际optimizer update。LR3e-5、360步warmup、cosine至3e-6；AdamW beta0.9/0.95，矩阵weight decay0.01、向量与bias为0，clip1；gradient checkpointing。仅最终轮回复token CE，按全局labelled token数归一化。

每1,000步保存、保留最近一个完整checkpoint，新档发布后删除旧档。取消4,000步中测；最终12,000步使用既有全量5数学+2代码协议。所有新运行产物写DHW。每100步、首步和末步记录各轮16块p/r mean/std、beta mean/std、相对状态更新幅度、门梯度范数。深度外推暂不作为本轮目标。

这些是后续训练的配置规格，当前没有提交该版本的实验。MiniSGL FP16与既有BF16官方参考评测的精度差异须披露；官方SFT表格若仅引用论文，应标明reported。

## 验证状态与历史

已更新回归用例，覆盖16维投影、精确bias、解析初值、首块跨轮锁定、其他块的梯度、K=1基座等价、缓存生成及保存重载。当前只做源码语法、配置字段和Git差异等静态检查；模型测试及GPU验证未运行。

旧17槽草稿的两个排队验证作业`lr-261201105612-ogsmoke`、`lr-261201110305-ogsmoke2`都已在执行前确认Stopped。历史输入与停止证据保留在各自attempt目录；没有训练结果，也不适用于证明当前16槽版本通过验证。

实现位于独立DHW工作树，分支`codex/ordered-decay-gate`；Huginn/Ouro在跑作业的原源码和HEAD保持不变。`ordered-gate-inherited-source.json`记录此前继承的基线源码哈希。
