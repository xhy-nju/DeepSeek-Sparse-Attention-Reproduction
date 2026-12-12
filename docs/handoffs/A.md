# A 的任务说明 · Lightning Indexer 与因果 Top-k

迁入索引器和独立标量测试，检查并列分数、短前缀和未来位置的处理。请在 PR 中说明候选选择的规则，并记录下面的小算例。

**开始条件**　框架提交合入 main 后即可开始。B 需要等本 PR 合并。

请使用自己的 GitHub 账号接受[新仓库](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction)的协作者邀请。以下命令适用于 Windows PowerShell，需安装 [Git](https://git-scm.com/downloads) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

## 1. 确认迁移范围

源代码来自 [xhy-nju/deepseek-mla-reproduction 的 51abbf6](https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96)。只迁入下表文件，保留原文件内容。提交说明和 PR 应区分既有代码与自己完成的复核或修改。

| 来源与目标路径相同 | 需要核查的内容 |
| --- | --- |
| [`src/mla/indexer.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/src/mla/indexer.py) | 索引查询、共享键、非交错 RoPE、带权 ReLU 评分及因果选择。 |
| [`tests/test_indexer.py`](https://github.com/xhy-nju/deepseek-mla-reproduction/blob/51abbf694492f6223ecd57159a2d32689f25fd96/tests/test_indexer.py) | 独立标量评分、两类旋转、并列与边界测试。 |

测试直接从 `mla.indexer` 导入。保留框架的 `src/mla/__init__.py`，B 接入 DSA 时再统一导出。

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
Test-Path -LiteralPath src/mla/layer.py
```

上一行应显示 `True`。若为 `False`，先确认仓库和前置模块是否正确。然后创建分支并安装锁定依赖。

```powershell
git switch -c codex/a-indexer
uv sync --frozen
```

## 3. 按清单提取文件

以下操作只读取原仓库的指定版本。`git restore` 会改写清单中的文件并暂存，请只在刚创建的干净分支上执行一次。每条命令成功后再执行下一条。

```powershell
git fetch --no-tags https://github.com/xhy-nju/deepseek-mla-reproduction.git 51abbf694492f6223ecd57159a2d32689f25fd96
git restore --source=51abbf694492f6223ecd57159a2d32689f25fd96 --staged --worktree -- src/mla/indexer.py tests/test_indexer.py
git diff --cached --name-status
git diff --cached --exit-code 51abbf694492f6223ecd57159a2d32689f25fd96 -- src/mla/indexer.py tests/test_indexer.py
```

第一条差异检查应只列出上表 2 个路径。最后一条检查无输出表示暂存内容与源版本一致。无需合并原仓库的分支。

## 4. 运行验收

```powershell
uv run pytest -q tests/test_indexer.py
uv run pytest -q
```

按本项目的合并顺序，本模块应通过 11 项测试，此时全仓库预计通过 64 项。再做一次独立检查。设两行查询的绝对位置为 2 和 3，先手算各行的可见范围。分别用预算 2 和 1，检查未来位置与并列分数。将下面的 PowerShell 代码块整体复制运行。

```powershell
@"
import torch
from mla.indexer import causal_topk

scores = torch.tensor([[[2., 2., 1., 99.], [0., 3., 3., 1.]]])
idx, valid = causal_topk(scores, k=2, start=2)
print(idx.tolist(), valid.tolist())
assert idx.tolist() == [[[0, 1], [1, 2]]] and valid.all()
idx1, _ = causal_topk(scores, k=1, start=2)
assert idx1.tolist() == [[[0], [1]]]
print(idx1.tolist())
"@ | uv run python -
```

预算 2 时，两行应该选出 `[0, 1]` 和 `[1, 2]`。预算 1 时检查并列边界是否优先选较小下标。请再改变未来键的分数并复跑，说明哪一行的可见范围包含它。

## 5. 提交并发起 PR

检查暂存区，确认没有混入环境目录、实验输出或其他模块。测试失败时保留报错并先定位原因，提交信息按实际完成情况填写。

```powershell
git diff --cached --check
git diff --cached --stat
git commit -m "Migrate and verify the Lightning Indexer and causal top-k" -m "Source: https://github.com/xhy-nju/deepseek-mla-reproduction/tree/51abbf694492f6223ecd57159a2d32689f25fd96"
git push -u origin codex/a-indexer
```

1. 推送成功后打开[本分支的比较页面](https://github.com/xhy-nju/DeepSeek-Sparse-Attention-Reproduction/compare/main...codex/a-indexer?expand=1)。确认目标为 `main`、来源为 `codex/a-indexer`，在文件列表中逐一复核路径。
2. 点击 **Create pull request**。标题可用「A · Lightning Indexer 与因果 Top-k的迁移与验证」。正文附原仓库固定版本链接、本人执行的命令和实际结果。记录两种预算的实测下标、改变未来分数后的现象，以及为什么位置 2 的查询不能看到位置 3。
3. 提交 PR 后把链接发给负责人评审。若有修改意见，在同一分支修改并复测，用 `git add -- 文件路径` 只暂存相关文件，再提交并执行 `git push`，原 PR 会自动更新。遇到权限错误时先确认已接受邀请并使用正确账号登录。

合并后通知 B 更新 main，确认能导入 `mla.indexer`。
