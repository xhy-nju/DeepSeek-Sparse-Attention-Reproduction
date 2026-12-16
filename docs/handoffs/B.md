# B · 稀疏注意力与缓存解码

**负责范围**　将 [A 的候选集合](A.md) 接入 MLA，核对主注意力的计算范围和缓存状态，验证稀疏路径的数值正确性。[`DSA`](../../src/mla/dsa.py) 与 [C 的训练模块](C.md) 共用 `selected_attention`，训练与解码采用相同的候选聚合规则。[PR #2](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/pull/2)

## 主注意力如何使用候选

所有主注意力头共享候选位置。每个头读取入选位置的 KV 潜向量和位置键，重新计算内容分数与位置分数，屏蔽无效槽位后在候选内归一化。各头先在潜空间加权求和，再通过值投影和输出投影生成结果。

增量解码时，[缓存](../../src/mla/cache.py)中的潜向量、位置键和索引键共用一个有效长度。当前块按前缀长度确定绝对位置，计算成功后才更新长度。测试覆盖分块、越界、异常后继续写入和重置复用。

## 两种数值对照

[独立参考路径](../../benchmarks/dsa_verify.py)先稳定排序每个可见前缀，核对候选下标和有效位。随后显式展开各头的 K/V，在 softmax 前施加候选掩码。限制候选会改变归一化范围，因此比较实现误差时，两条路径应使用相同集合。

| 对照范围 | 组数 | 最大输出绝对误差 |
| --- | ---: | ---: |
| 稀疏取数与同集合显式掩码参考 | 162 | 1.073 × 10⁻⁶ |
| 其中预算覆盖全序列的配置，另与稠密 MLA 比较 | 90 | 7.153 × 10⁻⁷ |

[算子形状测试](../../tests/test_dsa.py)先缓存 42 个位置，再追加一个 token。索引器对 43 个位置评分，主注意力只对 5 个候选计算内容分数、位置分数和值聚合。该检查直接观察矩阵乘法的维度，可区分先取候选与全量打分后再掩码的执行方式。

## 复核方法

在仓库根目录执行以下命令。专项测试共 17 项。CPU FP32 数值对照覆盖种子 0、1、42，逐元素容差为 `rtol=1e-4`、`atol=1e-5`。

```shell
uv sync --frozen
uv run --frozen pytest -q tests/test_dsa.py
uv run --frozen python -m benchmarks.dsa verify --device cpu --seeds 0 1 42 --output-dir demo-results/B
```

检查 `demo-results/B/verify.csv` 的 162 行是否全部通过。按种子、批量、长度、预算和切分方式与[归档记录](../../results/dsa/verify.csv)逐组对照。
