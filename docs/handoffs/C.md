# C 的任务说明 · 关联检索、教师训练与索引器蒸馏

迁入检索数据、稠密教师、全历史预热及两条稀疏适配分支，复核监督信号与梯度隔离，并从零训练一个种子。

**开始条件**　等 B 的 PR 已合入 main。B 提供稀疏计算和包导出接口，只有 A 合入时无法执行本阶段的全部测试。

请使用自己的 GitHub 账号接受[新仓库](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction)的协作者邀请。以下命令适用于 Windows PowerShell，需安装 [Git](https://git-scm.com/downloads) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

## 1. 确认迁移范围

源代码来自 [xhy-nju/deepseek-mla-reproduction 的 51abbf6](https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96)。只迁入下表文件，保留原文件内容。提交说明和 PR 应区分既有代码与自己完成的复核或修改。

| 来源与目标路径相同 | 需要核查的内容 |
| --- | --- |
| [`benchmarks/retrieval.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/benchmarks/retrieval.py) | 生成独立键值配对、交换负控、全新键表和稠密教师。 |
| [`benchmarks/dsa_train.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/benchmarks/dsa_train.py) | 训练教师、预热索引器、适配主干与索引器并保存快照。 |
| [`tests/test_retrieval.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/tests/test_retrieval.py) | 检查数据划分、查询无答案泄漏、末行与全序列梯度。 |
| [`tests/test_distillation.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/tests/test_distillation.py) | 检查 KL 方向、梯度隔离、冻结参数及快照重载。 |

统一命令行依赖后续的质量评估和计时脚本，当前直接调用 `train`。本次用种子 0 验证训练流程，正式三种子实验由负责人统一执行。

## 2. 从最新 main 创建个人分支

在用于存放项目的目录打开 PowerShell。首次操作时运行以下两行。已有本地副本时，直接进入新仓库根目录。

```powershell
git clone https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction.git
Set-Location DeepSeek-Sparse-Attention-Reproduction
```

检查 `origin` 指向 `xhy-nju/DeepSeek-Sparse-Attention-Reproduction`，`git status --short` 应无输出。若有未提交改动，先保存再继续。确认提交姓名与邮箱属于本人，邮箱应与自己的 GitHub 账号关联，可使用 GitHub 提供的隐私邮箱。

```powershell
git remote -v
git status --short
git config user.name
git config user.email
```

如果姓名或邮箱为空或不正确，先在本仓库使用 `git config --local user.name "本人姓名"` 和 `git config --local user.email "本人邮箱"`，将引号内的示例内容换成自己的信息。

```powershell
git switch main
git pull --ff-only origin main
Test-Path -LiteralPath src/mla/dsa.py
```

上一行应显示 `True`。若为 `False`，先确认仓库和前置模块是否正确。然后创建分支并安装锁定依赖。

```powershell
git switch -c codex/c-indexer-training
uv sync --frozen
```

## 3. 按清单提取文件

以下操作只读取原仓库的指定版本。`git restore` 会改写清单中的文件并暂存，请只在刚创建的干净分支上执行一次。每条命令成功后再执行下一条。

```powershell
git fetch --no-tags https://github.com/xhy-nju/deepseek-mla-reproduction.git 51abbf694492f6223ecd57159a2d32689f25fd96
git restore --source=51abbf694492f6223ecd57159a2d32689f25fd96 --staged --worktree -- benchmarks/retrieval.py benchmarks/dsa_train.py tests/test_retrieval.py tests/test_distillation.py
git diff --cached --name-status
git diff --cached --exit-code 51abbf694492f6223ecd57159a2d32689f25fd96 -- benchmarks/retrieval.py benchmarks/dsa_train.py tests/test_retrieval.py tests/test_distillation.py
```

第一条差异检查应只列出上表 4 个路径。最后一条检查无输出表示暂存内容与源版本一致。无需合并原仓库的分支。

## 4. 运行验收

```powershell
uv run pytest -q tests/test_retrieval.py tests/test_distillation.py
uv run pytest -q
```

按本项目的合并顺序，本模块应通过 15 项测试，此时全仓库预计通过 96 项。在 CPU 上完整跑完教师 400 步、预热 400 步和两条各 200 步的适配分支。将下面的 PowerShell 代码块整体复制运行。

```powershell
@"
from pathlib import Path
from types import SimpleNamespace
import torch
from benchmarks.dsa_train import train

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
train(SimpleNamespace(device=torch.device("cpu"), seeds=[0],
                      output_dir=Path("demo-results/C")))
"@ | uv run python -
```

检查 `demo-results/C/training.csv` 的 28 条记录。教师入选检查点的 `accuracy` 和 `hit` 应均达到 0.90，比较 `initial` 与入选 `warm` 行的 `full_kl`，并比较 `backbone`、`joint` 在第 200 步的 `subset_kl`。快照留在 `demo-results/C/checkpoints/0/`，不得提交。注意这些都是验证指标。

## 5. 提交并发起 PR

检查暂存区，确认没有混入环境目录、实验输出或其他模块。测试失败时保留报错并先定位原因，提交信息按实际完成情况填写。

```powershell
git diff --cached --check
git diff --cached --stat
git commit -m "Migrate retrieval and verify two-stage indexer training" -m "Source: https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96"
git push -u origin codex/c-indexer-training
```

1. 推送成功后打开[本分支的比较页面](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/compare/main...codex/c-indexer-training?expand=1)。确认目标为 `main`、来源为 `codex/c-indexer-training`，在文件列表中逐一复核路径。
2. 点击 **Create pull request**。标题可用「C · 关联检索、教师训练与索引器蒸馏的迁移与验证」。正文附原仓库固定版本链接、本人执行的命令和实际结果。填写教师入选步数和验证准确率、预热前后的全历史 KL、两条分支的集合内 KL。说明哪项损失更新索引器，以及为什么集合内 KL 下降仍可能漏选证据。
3. 提交 PR 后把链接发给负责人评审。若有修改意见，在同一分支修改并复测，用 `git add -- 文件路径` 只暂存相关文件，再提交并执行 `git push`，原 PR 会自动更新。遇到权限错误时先确认已接受邀请并使用正确账号登录。

合并后通知负责人接入质量评估、计时、绘图和统一命令行，转交实际验证结果及尚未解决的问题。
