# C · 关联检索与索引器训练

**负责范围**　验证关联检索样本的构造，训练稠密教师，检查索引器预热与稀疏适配中的监督信号。以种子 0 完成单次训练和快照重载，再由负责人按相同协议汇总三个模型种子的结果。[PR #3](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/pull/3)

## 训练数据与监督信号

[数据生成器](../../benchmarks/retrieval.py)为每条样本抽取 64 个互异的键，独立分配 16 类值。末尾查询只含目标键和查询标记。交换目标记录与另一条异值记录的值时，查询保持不变，正确答案随之改变。这个对照检验教师能否利用记录中的值回答问题。

[训练程序](../../benchmarks/dsa_train.py)使用 [A 的索引评分](A.md)和 [B 的候选聚合](B.md)。教师训练、预热和适配分别使用数据种子 101、102、103。验证集固定为种子 201 的 1,024 条样本，测试集采用种子 301。

| 阶段 | 步数 | 优化目标与参数 |
| --- | ---: | --- |
| 稠密教师 | 400 | 以答案交叉熵更新 MLA 和分类头，按验证准确率选择快照 |
| 索引器预热 | 400 | 冻结教师，以各头注意力概率的均值为目标，在全部 65 个可见位置上最小化 KL 散度 |
| 仅适配主干 | 200 | 固定索引器参数，答案交叉熵更新 MLA 和分类头 |
| 联合适配 | 200 | 主干与分类头仍由答案交叉熵更新，索引器由 8 个入选位置上的 KL 散度单独更新 |

两条适配分支从同一预热快照出发，使用相同的训练样本。索引器输入和目标分布均停止梯度，集合内 KL 通过入选位置的原始分数更新索引器。候选集外的证据不参与这项损失，因此还需要对照 Hit@8 和答案准确率。

## 复核方法

在仓库根目录执行。[`test_retrieval.py`](../../tests/test_retrieval.py) 与 [`test_distillation.py`](../../tests/test_distillation.py) 共 15 项，覆盖样本重放、末行与完整前向的梯度对照、KL 方向、参数冻结和快照校验。

```shell
uv sync --frozen
uv run --frozen pytest -q tests/test_retrieval.py tests/test_distillation.py
uv run --frozen python -m benchmarks.dsa train --device cpu --seeds 0 --output-dir demo-results/C
uv run --frozen python -m benchmarks.dsa evaluate --device cpu --seeds 0 --output-dir demo-results/C
```

在 `demo-results/C/` 下核对以下结果。

- **验证集。** `training.csv` 共 28 条记录。第 400 步入选的教师准确率和 Hit@8 均为 100%。预热使全历史 KL 从 1.621635 降至 0.053559。第 200 步的集合内 KL 在仅适配主干和联合适配时分别为 0.034726 和 0.017011。
- **测试集。** 评估时重载 `checkpoints/0/` 下的五份快照。筛选 `quality.csv` 中的 `split=test`、`strategy=warm`、`k=8`、`distance=all`，预热索引器命中 2,048 条，模型答对其中 2,047 条。

查看三种子[训练记录](../../results/dsa/training.csv)和[测试记录](../../results/dsa/quality.csv)时，按 `seed=0` 筛选即可逐项比较。
