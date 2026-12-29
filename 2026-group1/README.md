# 第一组 Cobza · 交互展陈页

最终网页在 product，使用 Three.js r160 载入 Ploopy Headphones Rev A。执行下面的命令后，在支持 WebGL 2 的浏览器打开 http://127.0.0.1:8080/?p=0 。滚动、左右方向键、底部进度条、部件点选、单件隔离和复位都可用于检查。

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory product
```

[在线体验 M19](https://cobza-ploopy.ances-piopio.workers.dev/) · [右耳驱动](https://cobza-ploopy.ances-piopio.workers.dev/?p=0.76) · [拆解全景](https://cobza-ploopy.ances-piopio.workers.dev/?p=1)

网页产品对应提交 `52e3199b`。2026 年 12 月 23 日发布到 Cloudflare Workers，11 个静态资源与仓库文件逐字节一致。复测结果见 [上线记录](dev-log/2026-12-23-上线.md)。

## 检查代码来源

开发机在 Windows 上使用 Python 3、httpx、Pillow、websocket-client、Node、Git 与 Chrome，无头测试使用 SwiftShader。Chrome 默认位置见命令行参数 --chrome。vLLM 在 DGX Spark 上提供 Qwen3.8-27B BF16。本地测试采用 SSH 回环转发，服务命令见下文。运行前先检查组内 GPU 进程。计量脚本中 3601740 是实验时的引擎 PID，换机或重启后重新从组内 nvidia-smi 结果确定，不沿用旧 PID 评估内存。

```sh
python -B tools/verify_import.py
python -B tools/verify_web.py ../traces
python -B tools/verify_web.py ../traces --studio
python -B tools/verify_web.py ../traces --museum
```

原始响应仅随课程包分发，保持 traces 与克隆目录平级，独立于 Git。M15 至 M17 用 --studio；M18 至 M19 用 --museum。前期的按轮导入记录不代表原始开发时间。

## 现场下发与失败定位

在新的独立克隆中按模块起始提交运行，一次只跑一个模块。M18 首次下发位于 3f196f1，保留源响应的局部反馈分支见 27a1c23。M19 首次下发位于 634755b。两项分别执行下列命令，并在上一项通过后再执行下一项。重跑模型不保证与历史响应逐字相同。进入最终版本的修复分支按 dev-log/2026-12-23-展陈页.md 与当时提交复核。

```sh
python -Bu harness/studio.py M18
python -Bu harness/studio.py M19
```

在具有源运行目录的测试副本中，局部样式修复使用 `python -Bu harness/refine_paper.py M18-20261222-235617`。M19 首次请求遇到长度上限，恢复命令为 `python -Bu harness/refine_scrub.py M19-20261223-001314`。局部修复会核查未改动的起始文件和有关失败记录。新开发结果会写入上级 evidence 目录。请使用未修改的检查脚本，验收通过的网页修改由执行器在当前测试副本上自动记录。新实验单独保留，避免与历史原件混用。运行 `python -Bu harness/visual_check.py` 将读取同级 evidence 下最终网页的全展开截图，交给本组局域网推理服务检查。

## 来源与边界

网页修改文本由组内执行器调用本地推理服务返回。任务、测试、执行器维护和文档使用外部工具协助。产品沿用开源 CAD、Three.js 和既有网页。保留各自许可和署名。评测代码在 eval，开发记录在 dev-log。解密后的任务、工作区、日志正文与模型权重均不放入本仓库。

---

## 早期系统与复现记录

**打开网页**　从仓库根目录启动本地静态服务器。

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory product
```

用支持 WebGL 的 Chrome 访问 http://127.0.0.1:8080/ 。`?p=0.5` 直接定位拆解中段。向下滚动逐批分开网格，向上滚动复原。点选部件查看说明，拖动旋转，点击复位恢复滚动视角。Three.js r160、GLB、部件清单和许可随网页提供，无构建步骤。ES 模块与 GLB 加载需要 HTTP。

## 复核来源

```sh
python -B tools/verify_import.py
python -B tools/verify_web.py
git log --reverse --oneline
```

运行第二项时需要同级 traces 目录，如目录不同可在脚本名后传入其绝对路径。两个核验脚本只读，需要 Python 和 Git，在由 bundle 克隆的仓库内运行。31 个 archive/import 提交按导入时间记录，源文件取自组内 Spark 存档。清单保留原运行编号、已知请求 ID 和 SHA-256。若需比较第 21、22 轮，先从 git log 找两笔编号，再用 git diff 查看 product。早期记录缺少原开发时的 Git 对象与部分即时验收，不能通过导入补出这些事实。

## 运行新模块

在独立克隆副本中测试。工作区与暂存区应为空，输出在仓库同级 evidence 及 TMP，验收通过会自动提交。Python 3.13.5、Node 24.12、Chrome、httpx 和 websocket-client 用于本轮测试。验收通过 CDP 操作真实浏览器，Node 执行模块语法检查。使用已配置的环境，或在项目独立虚拟环境安装上述两个 Python 包。

服务使用校内 DGX Spark，Qwen3.8-27B BF16，vLLM 0.32.0，TP=1，最大上下文 32768，单序列，KV 预算 5 GiB。沿用本组已运行的服务。相同部署的命令如下，需先确认本组端口空闲。

```sh
~/CobzaAgent/.venv/bin/vllm serve ~/CobzaAgent/models/Qwen/Qwen3.8-27B --config serving/full.yaml --dtype bfloat16
```

在本地另开一个终端转发本组端口。下例中 spark 为自备 SSH 别名。M13 以 8d83533 为起点。M14 第一次使用原任务说明，第二次更明确地描述镜头距离，最终采用后者。按照下列顺序在独立克隆中运行，不能把已有全部模块的最终副本当作起点。

```sh
ssh -N -L 127.0.0.1:18371:127.0.0.1:8000 spark
```

```sh
git clone . ../Cobza-lab
cd ../Cobza-lab
git switch -c reproduce 8d83533
python -B harness/site.py M13
```

要按最终采用的任务要求复现 M14，从原始 Cobza 仓库另开终端执行以下命令。

```sh
git clone . ../Cobza-optics
cd ../Cobza-optics
git switch -c reproduce-camera cef8979
python -B harness/site.py M14
```

每次通过后再运行下一行。默认 Chrome 路径针对 Windows，可通过 --chrome 指定。每个模块最多 3 次请求、累计输出上限 4000 token，单次最多 1500，模型请求受 2100 秒总预算限制，工具另有超时。模型输出经过结构校验并在独立副本执行。仅允许指定文件编辑和预置命令。此处的目录与工具限制不等于操作系统级隔离。

M12 实测先遇到两代布局规则冲突。另从原始 Cobza 仓库根目录建立同级副本，复演实际采用的首次响应。重放无需请求模型。如果选择发起全新推理，则在同一起点运行不带 --replay 的 M12 命令。

```sh
git clone . ../Cobza-replay
cd ../Cobza-replay
git switch -c replay 9047b71
python -B harness/site.py M12 --replay ../traces/M12-20261222-220609/request-001.sse
```

## 统一评测

课程资源来自 https://github.com/BUAA-CI-LAB/Capstone-Project/tree/master/2026-capstone/final-project 。按官方说明在本组私有环境准备 AppWorld 0.1.3.post1 和 OdysseyBench。为避免重用旧工作区，各版本目录要单独复制到新的实验根目录下，与 watch27b、official-20261211、odyssey-1220 平级。保留目录内的 harness、依赖与 full.yaml。复现说明见 eval/full/README.md。独立服务监控入口为 eval/full/serving/watch.py，与 full.yaml 一同放在 watch27b 下。评测程序会核验常驻服务日志、READY 状态和配置摘要，单独运行网页服务命令不能生成这些文件。

先将 LAB 设为独立实验目录的绝对路径。从仓库根目录整理如下三个目录，在本组私有 Linux 实验环境中分别运行。复制 eval 时包含 full 和 think 子目录，启动 pair.sh 只使用该目录顶层的基准程序。以下编号需在新工作目录中使用，避免与已有任务冲突。xhigh 运行时间很长，前缀对照脚本会检查其判分文件与模型空闲状态。

```sh
test -n "$LAB" || exit 1
cp -R eval/full "$LAB/bf16-1222"
cp -R eval/think "$LAB/xhigh-1222"
cp -R eval "$LAB/prefix-pair-1222"
(cd "$LAB/bf16-1222" && bash run.sh full01)
(cd "$LAB/xhigh-1222" && bash run.sh think01)
(cd "$LAB/prefix-pair-1222" && bash pair.sh)
```

LAB 指向准备好的独立实验根目录。基准与扩展思考只需运行对应的 run.sh。统一评测的版本在网页续作前冻结，本次沿用已有的四轮测量，未将分数归于新网页工具。判分按题记录，缓存对照仅在同一台机器内比较。

## 资料与边界

- CAD 来自 [Ploopy Headphones RevA](https://github.com/ploopyco/headphones)，由 tools/convert-ploopy.cjs 转换为 GLB，保留原许可及部件映射。渲染使用 [Three.js](https://github.com/mrdoob/three.js/tree/r160)。
- historical/harness 保留原执行器，harness 复用本组 Cobza 的 ModelClient 与流式记录层。网页编辑由本组服务返回。外部工具辅助了材料整理、归档、测试和执行器衔接。历史人工处理和本次重放见 dev-log。
- 原始网页续作记录单独放在交付包的 traces 目录，与解包后的 Cobza 仓库平级，交付包另附旧网页原始记录、评分及去正文的评测索引。不要把评测私有工作区、解密题目、模型权重、登录信息或浏览器配置目录加入 Git。
