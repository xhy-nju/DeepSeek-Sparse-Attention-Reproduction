# A · Lightning Indexer 与因果 Top-k

**负责范围**　核对索引投影、位置编码和多头评分，验证每个查询只能选择已经可见的位置。模块向 [B 的稀疏注意力](B.md) 提供候选下标及有效位，向 [C 的蒸馏训练](C.md) 提供可求导的原始分数。[PR #1](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/pull/1)

## 从分数到候选位置

[`LightningIndexer`](../../src/mla/indexer.py) 用 MLA 的查询潜向量生成多头索引查询，用输入生成共享索引键和带符号的头权重。每个头先对点积应用 ReLU，再按头权重加权求和。权重可以为负，因此最终分数也可以为负。

`causal_topk` 接收形状为 `[B,Q,S]` 的分数。块内第 `i` 行只能访问位置 0 到 `start + i`，包括自身。分数并列时优先选择较早位置，入选下标按时间排序。短前缀中不足预算的槽位由 `valid` 标记为无效。

## 边界算例

设两行查询的绝对位置分别为 2 和 3。表中的数组按键位置 0～3 排列。

| 查询位置 | 原始分数 | 可见位置 | 预算 2 | 预算 1 |
| ---: | --- | --- | --- | --- |
| 2 | `[2, 2, 1, 99]` | 0～2 | `[0, 1]` | `[0]` |
| 3 | `[0, 3, 3, 1]` | 0～3 | `[1, 2]` | `[1]` |

把两行位置 3 的分数都改为 100 后，第一行的结果保持不变，第二行在预算 1 下改选位置 3。这个例子把可见范围和并列选择分开检验。

## 复核方法

在仓库根目录执行。[`test_indexer.py`](../../tests/test_indexer.py) 的 11 项测试覆盖独立 FP64 投影与评分、两种旋转配对方式、可见范围和非法预算。

```shell
uv sync --frozen
uv run --frozen pytest -q tests/test_indexer.py
```

以下 PowerShell 示例可直接核对表格与扰动结果。

```powershell
@"
import torch
from mla import causal_topk

scores = torch.tensor([[[2., 2., 1., 99.], [0., 3., 3., 1.]]])
for k, expected in [(2, [[0, 1], [1, 2]]), (1, [[0], [1]])]:
    ids, valid = causal_topk(scores, k=k, start=2)
    assert valid.all() and ids[0].tolist() == expected
scores[:, :, 3] = 100
assert causal_topk(scores, k=1, start=2).indices[0].tolist() == [[0], [3]]
"@ | uv run --frozen python -
```
