# Git 常用指令手册

## 1. 概述

一次实验想保留轨迹优化代码，工作目录里却同时有调参草稿。要让同伴取到准确版本，需要先选定哪些文件进入提交，再把这个提交发布到指定分支。沿用 YOPO 的开发分支，依次检查工作区、暂存区、本地历史和远程分支。

## 2. 基础与定义

一个文件可能同时有三个版本。工作区是编辑器里保存的内容，暂存区记录下一次普通提交将采用的快照，`HEAD` 通常指向当前分支最新的提交。

| 想确认的差异 | 比较的两端 | 命令 |
| --- | --- | --- |
| 编辑后还有哪些改动待选 | 暂存区与工作区的已跟踪内容 | `git diff` |
| 下一次提交会改变什么 | `HEAD` 与暂存区 | `git diff --staged` |
| 是否遗漏了新增文件 | 工作区状态与未跟踪路径 | `git status --short` |

`origin` 是本例的远程仓库名。`origin/feat/minco` 是本地保存的远程分支位置，执行 `git fetch origin` 后再以它为起点创建开发分支。

## 3. 核心原理

假设 `src/example.py` 的已提交版本为 A。第一次编辑得到 B，执行 `git add src/example.py`，再继续编辑得到 C。此时 `HEAD`、暂存区和工作区依次保存 A、B、C。

`git diff --staged` 显示 A 到 B，`git diff` 显示 B 到 C。直接执行普通的 `git commit` 会提交 B，C 中新增的改动留在工作区。若希望 C 一起发布，在提交前再次暂存该文件并复核差异。

<details class="kt-derivation" id="git-staged-example">
<summary>同一文件的两次编辑</summary>

在已有一次提交的练习分支中，先修改已跟踪的 `src/example.py` 并保存，按以下顺序检查。

```bash
git add -- src/example.py
# 再编辑同一个文件并保存
git status --short
git diff --staged -- src/example.py
git diff -- src/example.py
```

当两次编辑都留下差异，状态为 `MM`。第一列记录暂存区相对提交的变化，第二列记录工作区相对暂存区的变化。若要重新选择，`git restore --staged -- src/example.py` 将暂存版本恢复到 A，工作区仍保留 C。

</details>

提交把选定的快照写进本地历史，推送再请求远程分支指向该提交。下面的[分支操作](#二克隆与提交流程)把这两步连起来。

## 4. 实现与应用

### 一、Git 命令索引

<details class="kt-derivation" id="git-command-reference">
<summary>仓库、分支与历史操作</summary>

#### 1. `git clone <仓库地址>`

从远程仓库克隆项目到本地。

```bash
git clone https://github.com/xxx/project.git
```

---

#### 2. `git status`

查看当前仓库状态，包括修改、暂存、未跟踪文件。

```bash
git status
```

---

#### 3. `git branch`

查看本地分支。

```bash
git branch
```

---

#### 4. `git branch -r`

查看远程分支。

```bash
git branch -r
```

---

#### 5. `git branch -a`

查看所有分支，包括本地和远程。

```bash
git branch -a
```

---

#### 6. `git branch --show-current`

查看当前所在分支。

```bash
git branch --show-current
```

---

#### 7. `git fetch origin`

获取远程仓库最新提交和分支信息，但不修改当前代码。

```bash
git fetch origin
```

---

#### 8. `git fetch origin --prune`

更新远程分支信息，并删除已经失效的远程分支引用。

```bash
git fetch origin --prune
```

---

#### 9. `git fetch --all --prune`

更新所有远程仓库的信息。

```bash
git fetch --all --prune
```

---

#### 10. `git switch <分支名>`

切换到已有本地分支。

```bash
git switch main
```

---

#### 11. `git switch -c <新分支名>`

从当前代码创建并切换到新的本地分支。

```bash
git switch -c feat/test
```

---

#### 12. `git switch -c <新分支> origin/<远程分支>`

基于某个远程分支创建自己的本地分支。

```bash
git switch --no-track -c feat/minco-hjr origin/feat/minco
```

---

#### 13. `git branch <新分支名>`

创建新分支，但不切换过去。

```bash
git branch feat/test
```

---

#### 14. `git branch -d <分支名>`

删除已经合并的本地分支。

```bash
git branch -d feat/test
```

---

#### 15. `git branch -D <分支名>`

强制删除本地分支。

```bash
git branch -D feat/test
```

---

#### 16. `git add <文件>`

把指定文件加入暂存区。

```bash
git add README.md
```

---

#### 17. `git add .`

把当前目录下所有修改加入暂存区。

```bash
git add .
```

---

#### 18. `git restore <文件>`

撤销尚未加入暂存区的文件修改。

```bash
git restore README.md
```

---

#### 19. `git restore --staged <文件>`

把文件从暂存区移出，但保留文件修改。

```bash
git restore --staged README.md
```

---

#### 20. `git diff`

查看尚未执行 `git add` 的代码修改。

```bash
git diff
```

---

#### 21. `git diff --staged`

查看已经加入暂存区、准备提交的修改。

```bash
git diff --staged
```

---

#### 22. `git diff <分支1>..<分支2>`

比较两个分支之间的代码差异。

```bash
git diff main..feat/minco-hjr
```

---

#### 23. `git diff --stat <分支1>..<分支2>`

查看两个分支修改了哪些文件以及修改量。

```bash
git diff --stat origin/feat/minco..feat/minco-hjr
```

---

#### 24. `git commit -m "<提交说明>"`

提交暂存区中的修改。

```bash
git commit -m "Add dynamic obstacle support"
```

---

#### 25. `git log`

查看当前分支的完整提交历史。

```bash
git log
```

---

#### 26. `git log --oneline`

简洁查看提交历史。

```bash
git log --oneline
```

---

#### 27. `git log <分支名> --oneline`

查看指定分支的提交历史。

```bash
git log origin/feat/minco --oneline
```

---

#### 28. `git log --graph --decorate --oneline --all`

查看所有分支的提交、分叉和合并关系。

```bash
git log --graph --decorate --oneline --all
```

---

#### 29. `git show <commit>`

查看某一次提交具体修改了什么。

```bash
git show a1b2c3d
```

---

#### 30. `git pull`

抓取上游更新，再按参数与配置整合到当前分支。

```bash
git pull
```

---

#### 31. `git pull --rebase`

获取远程更新，并把自己的提交接到最新远程提交之后。

```bash
git pull --rebase
```

---

#### 32. `git push`

把当前本地分支的提交推送到对应远程分支。

```bash
git push
```

---

#### 33. `git push -u origin <分支名>`

第一次把本地新分支推送到远程，并建立跟踪关系。

```bash
git push -u origin feat/minco-hjr
```

设置上游后，常规更新可以沿用这个目的分支。

```bash
git push
```

---

#### 34. `git push origin --delete <分支名>`

删除远程分支。

```bash
git push origin --delete feat/test
```

---

#### 35. `git remote -v`

查看远程仓库名称和地址。

```bash
git remote -v
```

---

#### 36. `git remote show origin`

查看 `origin` 的详细信息以及本地、远程分支跟踪关系。

```bash
git remote show origin
```

---

#### 37. `git stash`

临时保存已跟踪文件的修改。需要包含未跟踪文件时加 `-u`。

```bash
git stash
```

---

#### 38. `git stash list`

查看已经保存的 stash。

```bash
git stash list
```

---

#### 39. `git stash pop`

应用最近一份暂存记录，应用成功后移除该记录。发生冲突时记录保留。

```bash
git stash pop
```

---

#### 40. `git merge <分支名>`

把指定分支合并到当前分支。

```bash
git merge feat/minco-hjr
```

---

#### 41. `git rebase <分支名>`

把当前分支的提交重新接到另一个分支最新提交之后。

```bash
git rebase main
```

---

#### 42. `git reset --soft HEAD~1`

撤销最近一次 commit，但保留修改，并保持在暂存区。

```bash
git reset --soft HEAD~1
```

---

#### 43. `git reset HEAD~1`

撤销最近一次 commit，保留代码修改，但取消暂存。

```bash
git reset HEAD~1
```

---

#### 44. `git reset --hard HEAD~1`

把当前分支移到上一提交，并用其内容重置暂存区与工作区。

```bash
git reset --hard HEAD~1
```

> 注意：该操作会丢弃已跟踪文件中尚未保存到提交的修改。共享历史上的回退可用下一条 `git revert`。

---

#### 45. `git revert <commit>`

通过创建新的 commit 撤销指定历史提交。

```bash
git revert a1b2c3d
```

适合撤销已经推送到远程的提交。

---

#### 46. `git tag`

查看所有标签。

```bash
git tag
```

---

#### 47. `git tag <标签名>`

给当前提交创建标签。

```bash
git tag v1.0
```

---

#### 48. `git push origin <标签名>`

把标签上传到远程。

```bash
git push origin v1.0
```

---

</details>

### 二、克隆与提交流程

以下示例从共享分支 `origin/feat/minco` 建立个人分支 `feat/minco-hjr`。运行时将示例仓库地址替换为自己的地址。

#### 1. 仓库克隆

```bash
git clone https://github.com/xxx/YOPO-swarm.git
cd YOPO-swarm
```

---

#### 2. 远程仓库检查

```bash
git remote -v
```

---

#### 3. 远程分支同步

```bash
git fetch origin --prune
```

列出本地分支和远程跟踪分支，确认起点已经取回。

```bash
git branch -a
```

星号指向当前分支。这里仍在 `main`，基础分支出现在远程跟踪列表中。

```text
* main
  remotes/origin/main
  remotes/origin/feat/minco
```

---

#### 4. 本地分支创建

```bash
git switch --no-track -c feat/minco-hjr origin/feat/minco
```

新分支从刚才取回的提交开始。用分支名核对切换结果。

```bash
git branch --show-current
```

本例的输出应与刚创建的个人分支同名。

```text
feat/minco-hjr
```

---

#### 5. 分支首次推送

```bash
git push -u origin feat/minco-hjr
```

基础分支提供起点，个人远程分支接收后续提交。

```text
origin/feat/minco
        │
        │ 基于该分支创建
        ▼
feat/minco-hjr
        │
        │ git push
        ▼
origin/feat/minco-hjr
```

---

#### 6. 代码开发

修改代码后，先从状态列表找到需要发布的文件。

```bash
git status
```

再逐行核对工作区相对暂存区的差异。

```bash
git diff
```

---

#### 7. 修改暂存

本次只提交轨迹优化代码。暂存后检查整个暂存区，确认调参草稿仍留在工作区。

```bash
git add -- src/example.py
git diff --staged
git status --short
```

#### 8. 修改提交

```bash
git commit -m "Add MINCO trajectory optimization"
```

用最新一行的提交号标记这次实验。

```bash
git log --oneline
```

---

#### 9. 远程分支推送

首次推送已建立上游关系。推送后重新获取远程状态，比较本地与远程跟踪分支的提交号。

```bash
git push
git fetch origin
git rev-parse HEAD
git rev-parse origin/feat/minco-hjr
```

### 三、日常开发流程

在已建立上游的开发分支上，先确认当前分支和本地状态。工作区干净时，可以尝试快进同步。若历史已经分叉，先用提交图查看双方新增的提交，再决定如何整合。

```bash
git status --short --branch
git pull --ff-only
git log --graph --decorate --oneline -10
```

完成修改后，重复差异检查、暂存、提交和推送。用 `git show HEAD` 复查刚提交的内容，再对照 `git status --short`，可以分清他人能取得的代码与本地继续编辑的草稿。

## 5. 分析与总结

### 四、YOPO 分支结构

```text
origin/feat/minco
        │
        │ 原始基础分支
        ▼
feat/minco-hjr
        │
        │ 本地开发
        ▼
origin/feat/minco-hjr
```

回到最初的 A、B、C 三个版本。若远程开发分支与本地 `HEAD` 同为 B，队友检出的就是 B。即便此时本机运行的是 C，推送也已经成功。复现实验时要同时记录提交号和运行前的工作区状态。

## 6. 关联与参考

- [Git 差异比较](https://git-scm.com/docs/git-diff)列出工作区、暂存区和提交之间的比较方式。
- [分支切换与创建](https://git-scm.com/docs/git-switch)给出新分支的起点和跟踪设置。
- [远程推送](https://git-scm.com/docs/git-push)说明源分支与目标引用的关系。
- [多 GPU 训练部署与恢复](02_training-infrastructure/01_multi-gpu-training-deployment-guide.md)用提交号和实验配置定位训练版本。
