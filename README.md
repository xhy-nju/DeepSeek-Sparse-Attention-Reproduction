# DeepSeek Sparse Attention 复现

本项目研究 DeepSeek-V3.2 的稀疏注意力（DSA）。以单层多头潜在注意力（MLA）为主干，比较不同候选选择策略对证据命中率、答案准确率、预填充与解码延迟的影响。实验使用 PyTorch、CPU 和合成数据。

**代码来源与范围**　本仓库从 [xhy-nju/deepseek-mla-reproduction 的固定版本 51abbf6](https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96) 分模块迁移已有实现并进行复核。原仓库已有完整的 DSA 实现和实验记录。下表列出本次协作的计划，实际贡献以各自的迁移、验证、问题修复与评审记录为准。

## 迁移计划

| 负责人 | 负责内容 | 验收依据 |
| --- | --- | --- |
| 仓库负责人 | 建立项目环境，迁入 MLA 主干、缓存及基线实验，最后完成系统集成和报告 | 基线数值对照、完整测试、三种子实验及图表复核 |
| [A](docs/handoffs/A.md) | Lightning Indexer 与因果 Top-k | 独立评分、可见范围和并列选择 |
| [B](docs/handoffs/B.md) | 稀疏注意力、分块解码、包接口及显式掩码参考 | 同候选集合等价性、缓存行为及 162 组数值对照 |
| [C](docs/handoffs/C.md) | 关联检索数据、稠密教师、索引器预热与稀疏适配 | 数据隔离、梯度隔离及单种子训练复跑 |

合并顺序为 **A → B → C → 负责人集成**。A 的索引器是 B 的依赖，B 接通的稀疏计算路径供 C 训练使用。每个模块单独提交 PR，附上实际运行的命令、结果及本人核查的内容。

## 基线复现

框架提交包含 [MLA 层](src/mla/layer.py)、[缓存](src/mla/cache.py)、[设计文档](docs/MLA-Design.md)、基线测试与实验脚本。包入口在这一阶段沿用[原 MLA 版本的导出接口](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/2d27522749f6d0921c5160f5d3b5aca3d0e7e47d/src/mla/__init__.py)，以便在索引器和 DSA 接入前独立运行。其余框架文件及依赖锁定沿用 51abbf6。

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Git 后，在仓库根目录运行以下命令。项目固定 Python 3.13.5、PyTorch 2.9.1、Matplotlib 3.10.8 和 pytest 8.4.2。首次安装需要联网，无需下载模型权重。

```shell
uv sync --frozen
uv run pytest -q
uv run python -m benchmarks.verify --device cpu --output-dir demo-results/mla
```

框架阶段在 CPU 上通过 53 项测试。以完整显式前向为参考，显式缓存和潜向量缓存各通过 42 组 FP32 数值对照，最大输出绝对误差为 `7.153e-7`。分模块合入后测试数量会增加。缓存与延迟实验可单独运行。

```shell
uv run python -m benchmarks.cache --device cpu --output-dir demo-results/mla
uv run python -m benchmarks.latency --device cpu --output-dir demo-results/mla
```

## 最终集成

C 合并后，仓库负责人从同一来源版本接入 `benchmarks/dsa_quality.py`、`benchmarks/dsa_profile.py`、`benchmarks/dsa_plot.py`、`benchmarks/dsa.py` 和 `tests/test_experiments.py`。统一入口依赖这几组文件，框架阶段只提供上面的基线命令。

按[原实验协议](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/docs/DSA-Design.md)复核训练、质量与性能。负责人整理 `docs/DSA-Design.md`、`results/` 及最终 README，区分原仓库归档与本仓库复跑结果，保留来源版本、设备和测量条件。训练快照及临时输出留在本地。

## 论文与实现参考

- DeepSeek-AI（2025），[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/html/2512.02556v1#S2.SS1)。第 2.1 节给出 DSA 的索引、选择和训练方法。官方[推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py)与模型权重采用 [MIT 许可](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/LICENSE)。
- DeepSeek-AI（2024），[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/html/2405.04434v5#S2.SS1)。第 2.1 节与附录 C 给出 MLA 的推导。[官方仓库](https://github.com/deepseek-ai/DeepSeek-V2#9-license)的代码采用 MIT 许可，模型权重受单独许可条款约束。
- 迁移来源及其他依赖说明详见[原项目的来源与许可](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/README.md#来源与许可)。
