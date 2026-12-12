# B 的任务说明 · 稀疏注意力、缓存解码与数值对照

在 A 的索引器之上接入稀疏注意力和包接口，比较显式掩码参考与候选取数路径，验证分块解码的正确性。

**开始条件**　等 A 的 PR 已合入 main。仅看到 A 的分支或开放的 PR 还不能开始本步骤。

请使用自己的 GitHub 账号接受[新仓库](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction)的协作者邀请。以下命令适用于 Windows PowerShell，需安装 [Git](https://git-scm.com/downloads) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

## 1. 确认迁移范围

源代码来自 [xhy-nju/deepseek-mla-reproduction 的 51abbf6](https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96)。只迁入下表文件，保留原文件内容。提交说明和 PR 应区分既有代码与自己完成的复核或修改。

| 来源与目标路径相同 | 需要核查的内容 |
| --- | --- |
| [`src/mla/dsa.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/src/mla/dsa.py) | 先取候选 KV，再按主注意力各头重新打分和聚合。 |
| [`src/mla/__init__.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/src/mla/__init__.py) | 替换框架阶段的导出列表，接通索引器和 DSA 接口。 |
| [`benchmarks/dsa_verify.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/benchmarks/dsa_verify.py) | 显式 K/V 掩码参考、稳定排序与数值对照矩阵。 |
| [`tests/test_dsa.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/tests/test_dsa.py) | 固定集合、因果性、缓存复用及实际算子形状测试。 |

本次只替换一个已有文件 `src/mla/__init__.py`。不要覆盖主干或 A 的索引器。统一命令行依赖后续的训练和评估模块，当前直接调用 `verify`。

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
Test-Path -LiteralPath src/mla/indexer.py
```

上一行应显示 `True`。若为 `False`，先确认仓库和前置模块是否正确。然后创建分支并安装锁定依赖。

```powershell
git switch -c codex/b-sparse-attention
uv sync --frozen
```

## 3. 按清单提取文件

以下操作只读取原仓库的指定版本。`git restore` 会改写清单中的文件并暂存，请只在刚创建的干净分支上执行一次。每条命令成功后再执行下一条。

```powershell
git fetch --no-tags https://github.com/xhy-nju/deepseek-mla-reproduction.git 51abbf694492f6223ecd57159a2d32689f25fd96
git restore --source=51abbf694492f6223ecd57159a2d32689f25fd96 --staged --worktree -- src/mla/dsa.py src/mla/__init__.py benchmarks/dsa_verify.py tests/test_dsa.py
git diff --cached --name-status
git diff --cached --exit-code 51abbf694492f6223ecd57159a2d32689f25fd96 -- src/mla/dsa.py src/mla/__init__.py benchmarks/dsa_verify.py tests/test_dsa.py
```

第一条差异检查应只列出上表 4 个路径。最后一条检查无输出表示暂存内容与源版本一致。无需合并原仓库的分支。

## 4. 运行验收

```powershell
uv run pytest -q tests/test_dsa.py
uv run pytest -q
```

按本项目的合并顺序，本模块应通过 17 项测试，此时全仓库预计通过 81 项。运行三个种子的完整数值对照。用单线程 CPU 比较两条路径的输出、分数和概率。将下面的 PowerShell 代码块整体复制运行。

```powershell
@"
from pathlib import Path
from types import SimpleNamespace
import torch
from benchmarks.dsa_verify import verify

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
verify(SimpleNamespace(device=torch.device("cpu"), seeds=[0, 1, 42],
                       output_dir=Path("demo-results/B")))
"@ | uv run python -
```

应生成 `demo-results/B/verify.csv`，覆盖 162 组配置。验收要求全部通过，容差为 `rtol=1e-4, atol=1e-5`。观察 `test_single_step_contractions_use_candidate_kv` 的算子断言，确认哪些运算读取完整历史，哪些仅在候选数上计算。

## 5. 提交并发起 PR

检查暂存区，确认没有混入环境目录、实验输出或其他模块。测试失败时保留报错并先定位原因，提交信息按实际完成情况填写。

```powershell
git diff --cached --check
git diff --cached --stat
git commit -m "Integrate sparse MLA decoding and verify against the masked reference" -m "Source: https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96"
git push -u origin codex/b-sparse-attention
```

1. 推送成功后打开[本分支的比较页面](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/compare/main...codex/b-sparse-attention?expand=1)。确认目标为 `main`、来源为 `codex/b-sparse-attention`，在文件列表中逐一复核路径。
2. 点击 **Create pull request**。标题可用「B · 稀疏注意力、缓存解码与数值对照的迁移与验证」。正文附原仓库固定版本链接、本人执行的命令和实际结果。填写数值对照的通过数、实测最大输出绝对误差、算子测试中的历史长度与候选数，并解释小预算为何用相同候选集合进行对照。
3. 提交 PR 后把链接发给负责人评审。若有修改意见，在同一分支修改并复测，用 `git add -- 文件路径` 只暂存相关文件，再提交并执行 `git push`，原 PR 会自动更新。遇到权限错误时先确认已接受邀请并使用正确账号登录。

合并后通知 C 更新 main，确认 `from mla import DSA` 可以运行。
