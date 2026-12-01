# 在另一个集群同步当前 LoopRes 代码

```bash
git clone --branch codex/ordered-decay-gate --single-branch https://github.com/elixir1750/LoopRes.git
cd LoopRes
```

当前分支包含论文对齐的 Huginn/Ouro 实现、MiniSGL continuous batching 适配、每1000步保留最近一个完整 checkpoint 的轮换，以及实验性的 ordered gate。Huginn/Ouro 的既有验证记录在 docs/paper-aligned-baselines.md 和 docs/minisgl-recurrent.md；这些记录包含 PT 特定路径与历史作业，不能直接当成新集群上的运行结果。

**Ordered gate已实现16槽版本，尚未进行模型测试或GPU smoke，本次没有提交实验。** 默认`W_p=0`、`b_p=[0,...,0,0.25]`，反向含当前项累加；第一块`p_0=r_0=1`精确锁住。初始`beta=0.5`且可学习。配置字段为`gate_layout: inclusive_locked_first`和`p_bias_init_last: 0.25`。

更新旧的8B YAML时，删除`p_init_first`和`p_init_last`，添加上述两个字段。旧17槽配置与权重不会被静默兼容；请从基座建立新模型，或单独设计明确的权重迁移。完整公式和初始化解析值见[ordered-gate-baseline.md](ordered-gate-baseline.md)。

## 可移植入口

按 README 分别建立训练环境和 MiniSGL 环境。模型实现依赖 transformers4.52.x 的 Qwen3 API，不能直接升级到4.53及以上；MiniSGL 使用 requirements_minisgl.txt 的独立环境。pip/FlashAttention 构建须在新集群的计算节点执行。

训练入口是 `torchrun --nproc_per_node <GPU数> -m scripts.train --config <本地配置.yaml>`。推理入口是 `python -m scripts.serve --checkpoint <本地checkpoint> --gpus 0`。`scripts/paper_baselines/` 是原 PT 调度/证据包装器，含冻结的原集群路径，不应在新集群直接启动。

## 从1.7B迁移到8B模型

现有 configs/huginn_2x.yaml、ouro_2x.yaml、ordered_decay_2x.yaml 都是1.7B配置，不能原样当作8B配置使用。复制目标 YAML 后，显式调整：

- model.name：新集群的8B基座路径；data.train：使用对应 tokenizer 和 teacher 子集处理后的 packed 数据路径。模型规模和 teacher 规模是独立选择。
- model.loop_layers 和 steps：从8B基座 config.num_hidden_layers 重新计算。若 decoder 层数能被4整除，局部循环2x可取中间一半层重复3轮；全栈 Ouro2x则是所有层重复2轮。不能直接沿用1.7B的[7,21)。
- training.output_dir 和 run_name：新集群持久存储。global batch = GPU数 × per_device_train_batch_size × gradient_accumulation_steps；若保持global16，调整GA时必须满足此等式。
- data.sample_length、实际max_steps、优化器及评测 sampling/repeats/judges：按待比较论文的目标模型协议冻结；12k步配置必须真的走满12k更新，数据不足时不能静默当作完成。

门块数默认16，投影输入维度从模型hidden_size自动推导，要求hidden_size可被块数整除。8B显存、步速与MiniSGL数值一致性尚未验证，需在目标计算节点做短验证。

模型权重、数据、虚拟环境和实验输出均不包含在Git中；同步代码后需在目标集群准备对应资产。
