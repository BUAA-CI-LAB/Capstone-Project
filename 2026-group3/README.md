# group3：本地Coding Agent与网页桌面系统

小组：group3。

## 提交版快速导航

- 在仓库根目录执行 `cd 2026-group3`。用浏览器直接打开 `product/index.html` 即可试用 StudyOS，无需部署模型。支持多窗口、虚拟文件系统、记事本、文件管理器、终端、计算器、待办、番茄钟、工作区恢复与文件迁移。
- 独立验收请在 Python 3.12 环境中安装浏览器依赖，输出目录每次使用新路径。此检查覆盖文本文件、待办、专注、恢复与迁移。

```bash
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python -m harness.check_transfer --product product --output traces/check-transfer-01
```

- 开发与复现使用 DGX Spark 上的 vLLM 服务。服务配置见 serving/observed_deployment.json，命令行 Agent 见 harness/，开发任务见 tasks/。开发命令可能生成 Git 提交，请在独立工作副本中运行。
- 统一评测见 docs/ODYSSEY_QUICKSTART.md、docs/ODYSSEY_PLANNER_RECOVERY.md、docs/APPWORLD_QUICKSTART.md 与 docs/APPWORLD_DOCUMENTED.md。固定题最终成绩分别为 5/5 和 4/5。评测需自行准备授权数据及相应环境。
- 公开版本保留开发顺序，已移除学号和个人邮箱并迁入小组目录。开发记录中的原始提交号对应服务器归档，公开分支提交号会变化。模型权重、虚拟环境、原始 Trace 和评测数据不随代码上传。

## 早期开发记录（以下按阶段保留）

2026-12-14：完成项目目录、模块需求、接口约定和验收清单的初版准备。
根据组员回传，Spark模型列表和一次普通聊天已通过；观察记录见serving/observed_deployment.json。
本地新增最小模型客户端、Trace、只读list_files工具和两轮协议小测，8项离线测试通过。
组员已回传Spark工具协议小测通过：2次模型请求、1次真实只读目录调用，回答与空目录结果一致。
2026-12-15：组员确认Playwright 1.66.0与Chromium 160.0.8195.19可启动。
本地新增D01-smoke编码循环、受限文件工具和浏览器验收，尚待Spark执行首次开发。
完整D01、其他桌面模块、通用Shell、完整操作系统级隔离、流式性能测量及统一评测尚未完成。
需求中的验收条目是待实现的检查标准，不表示已经通过。

## 项目要完成什么

1. 在课程DGX Spark上部署指定模型服务。
2. 自行实现命令行Harness，调用本地模型，执行文件操作、命令和浏览器检查。
3. 由Harness调用本地模型，分模块生成、运行、自检和修复网页桌面代码。
4. 完成OdysseyBench与AppWorld的固定10题，使用官方判定。
5. 至少进行一项计算或缓存方向的优化对比，保存两层Trace、Git历史和开发日志。

主任务代码生成应遵守课程来源要求。人员准备Harness、工具、模块需求和只读验收；
product/中的主任务产物由本组Harness调用本地模型生成，不能通过外部助手预先生成成品。

## 目录

- `serving/`：已收到的环境观察，原始启动日志仍待组员回传。
- `harness/`：模型客户端、Trace、文件工具、分阶段开发循环及浏览器验收。
- `tests/`：不调用模型的离线回归测试。
- `tasks/`：模块需求与人工准备的验收清单；后续存放只读自动验收脚本。
- `docs/interfaces.md`：模块共用接口和测试定位约定。
- `product/`：桌面产物目录，当前为空。
  本地准备目录未预填成品；服务器已有本地模型生成并验收通过的D01-smoke产物。
- `eval/`：待接入的官方评测适配与评分结果。
- `traces/`：每次远程小测新建一个目录，保存原始请求、响应、工具和指标快照。
- `dev-log/`：随开发更新的过程记录。

实现与测量步骤见 `PROJECT_PLAN.md`。

## 下一步：客户端和工具协议小测

本阶段只使用Python标准库，不需要安装新的依赖。保持终端A的模型服务运行，
在终端B的项目根目录执行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.smoke --base-url http://127.0.0.1:8103/v1 --model group3-desktop-fp8
```

第一条测试不连接模型。第二条小测固定最多两次模型请求和一次只读目录操作：
模型提出list_files，程序真实列出product目录，回填结果，再让模型组织简短回答。
它验证客户端与工具协议，不生成桌面代码，不算D01验收或统一评测结果。
此小测使用命名工具选择，后续完整Agent的自主工具选择尚未验证。

### 怎样看结果

- 终端打印Trace目录及summary，正常为status=protocol_pass、llm_calls=2、tool_calls=1。
- 人工检查answer是否忠实反映tool_result；protocol_pass仅代表有限协议检查通过。
- 每次结果位于traces/smoke/<UTC时间与随机编号>/，不覆盖旧运行。
- events.jsonl保存模型和工具事件；llm-*.request.json保存完整请求；
  llm-*.response.body保存原始响应字节，*.error.body保存HTTP错误正文。
- metrics-before.txt和metrics-after.txt为同服务/metrics原始快照。采集失败会记事件，
  不将其伪装为成功，也不直接将整个共享服务计数归因于本次请求。
- 本阶段非流式，仅记录请求耗时；TTFT、TPOT为null，未测，不能当作性能评测。
  在正式性能运行前另加流式计时与周期采样。
- API Key只从环境读取，不写入请求日志或配置。不要把真实密钥写入任务消息。

出现错误时先保留整次Trace目录，不反复批量重试。回传summary.json与对应错误正文。
服务器当前已有的serving/logs和serving/checks保留，不清理或覆盖。

## 第一个开发目标

先在D01窗口管理中验证最小开发流程：模型通过工具实际写文件，
浏览器打开页面、操作一个窗口并返回检查结果；若失败，Agent读取真实报错继续修复。
然后完成D01全部验收，再推进D02、D03、D04。
不要求为了演示而制造失败；成功、失败和预算终止都如实记录。

## 第四步：首次D01窗口开发

本次更新包只更新代码与需求，不含.git、product产物、旧Trace或服务日志。
服务器更新使用unzip -o（覆盖准备程序），不要用-n跳过旧程序；保留服务器已有Git仓库。

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.run_d01
```

本轮验收说明见tasks/D01-smoke.md。先调用模型生成计划，然后由模型自主选择文件工具和run_check。
固定验收会打开本地index.html、点击启动记事本占位窗口、真实拖动、关闭和重开，并记录截图。
这不等于D01全部功能完成，也没有验证后续文件持久化或应用功能。

每轮工作区为traces/d01-smoke/<run_id>/workspace/product。正式product中的未提交内容会阻止运行，
以免覆盖其他人工作。失败或预算耗尽时保留工作区，不发布到正式product，也不覆盖旧Trace。
测试通过且代码未在测试后修改，才复制到正式product，并由Harness生成Git提交。
Git提交使用明确的本地自动化身份group3-harness <group3-harness@localhost>，不代表成员邮箱，
不修改全局Git配置。运行前自动将本轮准备程序和验收记录为准备提交，来源仍是人工辅助开发。

默认最多16次模型调用（包含规划）、30次工具调用、2400秒循环预算。
模型请求默认等待600秒（`--request-timeout`），编码输出上限1536 token（`--max-output-tokens`），
规划输出上限256 token。每次请求等待同时受剩余循环预算约束；每次浏览器验收最多60秒，阶段之间检查剩余预算，
最终指标采集另有最多10秒等待。单次HTTP读取超时不是严格的整个进程硬时限。
输入按保守UTF-8字节预算裁剪最近完整工具轮，保留任务、计划、文件清单和最新检查状态。
原始完整请求和响应始终保存在Trace中，不能把裁剪后的上下文当作全部原始过程。

每次check-XXX目录包含result.json、截图、browser-trace.zip；父目录保存命令stdout/stderr。
浏览器验收由固定命令执行，不向模型提供任意Shell；超时清理本次创建的验收进程组。
路径限制、独立工作区与固定命令属于当前约束，尚不能宣称具备完整OS沙箱隔离。

成功预期status=passed、acceptance_passed=true，以及product_commit。
这只是有限小测通过，仍需人工查看截图和实际产物；如果passed_uncommitted，保留产物并排查Git。
如果error或budget_exhausted，先回传summary、最后工具错误和check结果，不盲目反复重跑。

## 2026-12-17：慢速生成下的超时修复

已收到12月15日D01-smoke的原始Trace和服务日志。前两次请求耗时99.42秒和98.14秒，
第三次在180.01秒超时；同期服务仍持续生成约3.2～3.3 token/s，结束后指标接口也正常响应。
这是本次客户端等待上限不足的直接证据；尚未验证生成慢是否由共享负载、eager或其他因素导致。
旧Trace只生成了index.html，引用的styles.css和app.js尚未写出，浏览器检查次数为0。
完整分析和本次改动见dev-log/2026-12-17-d01-timeout.md。

更新包在远程家目录解压（保留原.git、Trace、服务日志和product）：

```bash
cd ~
unzip -o final-project-desktop-step05.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
curl --fail --silent --show-error --max-time 15 http://127.0.0.1:8103/v1/models
```

离线测试通过且接口正常后，只启动一次验证：

```bash
python -m harness.run_d01 --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400
```

不需要重启模型服务。上限只是等待预算，不保证任务在此时间内成功；40分钟循环预算不是耗时预测。
本次仍非流式，完整响应返回后才执行工具；输出截断时不执行不完整工具调用。
新Trace记录每次请求的等待上限和输出上限，保留所有失败；不自动重试超时请求。
新运行从正式product创建独立工作区，不会自动接着旧失败工作区续写。旧失败工作区原样保留。

## 第六步：双窗口与点击置顶

前提：服务器保留D01-smoke通过后的正式product及Git提交。不要删除或重新初始化仓库。
回传核查记录见dev-log/2026-12-17-d01-success-review.md；本轮准备见dev-log/2026-12-17-two-windows-preparation.md。
本阶段任务为tasks/D01-two-windows.md，不代表完整D01。

更新包不含.git、product、Trace或服务日志，只更新准备代码和文档：

```bash
cd ~
unzip -o final-project-desktop-step06.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
curl --fail --silent --show-error --max-time 15 http://127.0.0.1:8103/v1/models
```

确认离线测试通过、接口模型名正确后，在独立开发会话运行（模型服务保留原来的会话）：

```bash
tmux new-session -A -s group3-development
```

进入后执行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage two-windows \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-two-windows-$(date -u +%Y%m%d-%H%M%S).log"
```

退出查看按Ctrl+B、松开、再按D；回来看用tmux attach -t group3-development。
网络断开后开发进程可继续在服务器会话中运行，不要直接再开第二个开发任务。

新Trace位于traces/d01-two-windows/<run_id>/，summary.task应为D01-two-windows。
run_check固定选择harness.check_two_windows，模型不能传入任意脚本路径。
检查两窗重叠、真实鼠标点击聚焦、z-index和elementFromPoint实际遮挡、两窗拖动、关闭隔离及重开。
还检查Desktop.windows的open/close/focus接口存在；接口存在本身不证明实现复用，需源码复核。
check-XXX保存四张关键截图、浏览器Trace、坐标及层级断言；失败时保存failure.png和报错。
当前阶段仍未验收缩放、最小化、恢复、左右贴靠、文件系统或真正文本编辑。

文件哈希、每个文件本次写入次数、最近工具结果及检查次数作为程序状态保留，
即使较早聊天历史被裁掉也继续提供；它们是操作事实，不是“功能已完成”的声明。
initial-product-hashes.json记录继承的起始成品，便于区分增量开发和已有产物复验。
此改动旨在减少重复生成，实际效果需本阶段Trace核实，不预填节省时间或成功率。
默认--stage smoke仍可复验旧小测，新阶段必须显式选择--stage two-windows。

## step07：修复反复读取但不开发的问题

双窗口首次运行重复读取三个文件30次后耗尽预算，没有写入或验收。
本地复现发现：整轮读取结果稍超原10000字节预算时，会被全部丢弃，使后续模型看不到刚读的源码。
step07保留最新完整工具观察，近似输入预算改为14000字节；仍超限就明确停止，不再静默丢弃。
相同版本相同范围连续读取两轮会提示，第三轮会明确报repeated_read_without_progress并保存失败。
read_file新增next_start_line，95行CSS读完前80行后应接着从81行读取。
完整记录见dev-log/2026-12-17-read-loop-fix.md。本地27项离线测试通过，DGX复测尚待采集。

```bash
cd ~
unzip -o final-project-desktop-step07.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
curl --fail --silent --show-error --max-time 15 http://127.0.0.1:8103/v1/models
```

通过后在原group3-development会话继续运行--stage two-windows；同第六步命令，
不提高工具调用次数，不重启健康服务，不删除旧Trace或正式product。

## step08：已有工作区验收收尾与自动检查点

双窗口运行20261217T103608955118Z-7641d646已生成四个文件，但在调用预算内未自主验收，
原summary仍为budget_exhausted。组员随后手动运行固定浏览器验收，全部通过。
此结果表述为“生成产物事后验收通过”，不能将原Agent运行改写为自主端到端成功。

更新后，不再重新跑模型生成：

```bash
cd ~
unzip -o final-project-desktop-step08.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.finalize_d01 --source-run 20261217T103608955118Z-7641d646
```

最后一条只调用浏览器和Git，不调用模型，不要求8103正在运行。
它核对来源阶段、原始写入内容/哈希与工作区，并检查正式product未被后续工作修改，
复制独立工作区重新验收；通过后备份旧product，发布已验收版本并提交Git。
来源工作区若被手动修改，会明确停止，不补造来源。不要删除报错所指文件来绕过检查。
旧summary、原始Trace保持不变，新记录保存在traces/d01-finalize/<run_id>/。
其中origin-*记录来源，previous-product为发布前备份，check-001为本次重新验收。
成功应为status=passed、acceptance_passed=true、published=true、llm_calls=0，并有product_commit。
若passed_uncommitted，产物已复制但Git提交未完成，保留记录排查，不重复生成。

未来run_d01开发循环新增程序检查点：有成功写入后连续两轮未验收，或模型调用预算即将结束时，
在剩余时间和总工具预算内主动执行固定验收。若失败，真实结果回填给模型继续修复。
工具事件增加origin=model/harness，summary增加harness_checkpoints与model_tool_calls，
tool_calls包含两者。程序检查结果以user观察回填，不伪造模型assistant/tool调用对。
本次收尾和未来策略变化分别记录，不把人员补验当作旧版本自动检查已经成功。

本地34项离线测试通过。完整说明见dev-log/2026-12-17-finalization-and-checkpoints.md。

## step09：窗口缩放、最小化与恢复

组员已回传双窗口收尾成功：20261217T112919131017Z-3751f919，
product_commit=9eed5d9377aaac98cfc4573a4dddcb251fc6cca2，published=true。
本阶段基于服务器已提交的四个产物文件增量开发，正式product保留，不重新开始。

新需求tasks/D01-window-controls.md；验收harness/check_window_controls.py，
先运行未改动的双窗口回归，再检查两窗缩放、最小320×200、最小化、两种恢复入口、
恢复时保留几何状态并置顶，以及恢复后拖动。不含贴靠或文件系统功能。

```bash
cd ~
unzip -o final-project-desktop-step09.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
curl --fail --silent --show-error --max-time 15 http://127.0.0.1:8103/v1/models
```

确认通过后，在原group3-development会话（如已在其中，不必再次attach）执行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage window-controls \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-window-controls-$(date -u +%Y%m%d-%H%M%S).log"
```

新Trace保存至traces/d01-window-controls/<run_id>/。
预期task=D01-window-controls，status=passed且acceptance_passed=true，并保存product_commit。
失败或耗尽预算时保留工作区，正式product仍为已完成的双窗口版本，不盲目重复运行。
若以后需要事后收尾，finalize_d01新增--stage window-controls，来源阶段必须匹配；
此选项只作故障恢复，不是正常开发步骤，不预先执行。
本地39项离线测试通过；真实新增功能的浏览器验收尚待DGX运行，不把离线测试当作功能成功。

## step10：固定已读取源码，避免交替循环读取

已完整检查失败运行20261217T113842471855Z-8845fdb6：源码按旧轮次被移除，
只剩“读过哪些行”的元数据，导致模型轮流重新读四个文件。该运行未写文件、未验收。
本轮用真实Trace做离线重放，固定已读源码后四个完整文件同时保留；未改变主任务产物或验收标准。

- 只把真实工具已读/已写的文本保存为版本化source_memory，未读部分不冒充完整。
- 原生消息原文仍存Trace；上下文使用明确标注的程序源码记忆和工具事实，避免重复携带长聊天轮。
- 当前所有文件的完整版本都已提供时，动态工具列表只提供write_file/run_check；
  文件被外部修改或新文件未读全时重新开放读取。模型仍自行选择修改内容或验收。
- 重复检测覆盖交替循环，保留自动验收检查点。
- 每次生成前通过同服务/tokenize预检chat输入，预留输出上限和512 token模板安全余量。
  分词请求独立记tokenize_calls，不算生成调用；原始分词请求/响应亦存Trace。
  32000字节仅为工作集保护上限，不拿它冒充token数。无法通过预检时明确停止，保留源码，不静默丢弃。

上传step10到家目录后：

```bash
cd ~
unzip -o final-project-desktop-step10.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.context_smoke --stage window-controls
```

第二条Python命令只读冻结副本并请求分词，不调用模型生成，不修改正式product。
本次四文件成品应返回status=context_preflight_pass、source_files=4、
available_tools为write_file/run_check、llm_calls=0，并显示prompt_tokens和max_model_len。
如果分词端点报错或预算不够，保留traces/context-smoke/<run_id>/并回传，不开始长任务。

通过后，在原group3-development会话执行同一window-controls开发命令：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage window-controls \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-window-controls-$(date -u +%Y%m%d-%H%M%S).log"
```

当前本地47项测试通过，真实材料的上下文重放通过；没有运行DGX生成或新增网页浏览器验收。
完整诊断和修改记录见dev-log/2026-12-17-source-memory-fix.md。
分词请求格式依据[vLLM 0.31 TokenizeChatRequest/Response](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/entrypoints/serve/tokenize/protocol.py)。

## step11：从已有工作区修复最小化/恢复按钮

已读到运行20261217T131747581730Z-3266f5ab的关键源码及检查结果：
缩放通过后，点击notes最小化按钮，窗口仍可见。windows.js已有minimize/restore，
但HTML无内联处理、app.js也没有给最小化/恢复按钮绑定点击事件。
同一文件版本随后重复执行7次同样失败的检查，本次对此增加执行策略约束。

新增--resume-run（同阶段Trace编号）及--repair-note（人员文字诊断）。
校验来源链/原始写入哈希，将已生成工作区复制到新Trace；不会改原运行，也不从正式旧成品重新生成。
程序显式读取继承源码，origin=harness，单独计harness_read_calls，然后重新验收。
模型获得完整源码、失败步骤、错误及堆栈尾部，在本地继续修复；不预写网页源码。
同版本验收失败后run_check暂时关闭，真正改变文件版本后再开放。
同一模型响应批量重复验收也会阻止；程序检查点仍可显式重验并记录来源。

```bash
cd ~
unzip -o final-project-desktop-step11.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

测试通过后，在开发tmux会话只运行一次：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage window-controls \
  --resume-run 20261217T131747581730Z-3266f5ab \
  --repair-note '最小化按钮点击后窗口仍可见；检查最小化和恢复按钮与已有窗口管理函数的事件绑定，保留已通过的缩放与双窗口功能。' \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-window-controls-resume-$(date -u +%Y%m%d-%H%M%S).log"
```

新Trace仍在traces/d01-window-controls/<新run_id>/，summary增加resume_source_run、harness_read_calls。
model_tool_calls不包含程序读取或检查；tool_calls为所有真实/尝试工具调用合计。
workspace-initial-hashes.json记录续修工作区起点，initial-product-hashes.json记录发布前正式成品；
finalize_d01校验续修来源链，防止继承文件被误认为本轮新生成。
失败不发布，成功后才更新正式product并提交；保留旧失败Trace和来源工作区。
如果来源文件、Git状态或正式product已改变而报错，保留材料排查，不删除文件来绕过校验。

当前50项离线测试通过，包括续修继承、模型修改、再次验收、计数、原记录保留及来源链验证。
没有运行DGX本地模型进行本次修复，真实效果待上述命令执行。
详情见dev-log/2026-12-17-window-controls-resume-repair.md。

## step12：左右贴靠与D01窗口范围回归

已收到完整window-controls成功包，gzip/CRC检查通过，正式产物、运行工作区和Trace哈希一致，
源码及截图复核通过；详情见dev-log/2026-12-18-window-controls-success.md后补记录。
本轮基于服务器正式product增量实现左右贴靠、退出贴靠恢复几何和拖动边界。
验收先回归双窗口/缩放/最小化恢复，再检查新功能。不引入文件系统或真正文本编辑。

```bash
cd ~
unzip -o final-project-desktop-step12.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.context_smoke --stage window-snap
```

离线测试通过、context_smoke返回context_preflight_pass后，在原开发tmux会话运行一次：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage window-snap \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-window-snap-$(date -u +%Y%m%d-%H%M%S).log"
```

本轮从已发布的正式product增量开发，不带旧window-controls的--resume-run。
新Trace在traces/d01-window-snap/<run_id>/，正常task=D01-window-snap、status=passed、
acceptance_passed=true并有product_commit；再人工核对左右并排和退出贴靠截图。
失败则保留工作区与完整Trace，不把旧阶段通过当作本阶段通过，不盲目从头重跑。
本地55项离线测试通过，新功能尚待DGX生成并验证。
通过后只说明我们定义的D01范围通过，尚未完成完整主任务或官方统一评测。

## step13：从贴靠工作区局部修复拖动

完整轻量诊断包已核对。运行20261217T173306940821Z-ac6d902d第一次检查已通过贴靠、
切换及恢复，但越界拖动失败；随后app.js用window-前缀排除控件，误把window-titlebar祖先也排除，
所有拖动提前返回，导致原双窗口回归失败。后四次写入与上一版本字节相同。

本轮新增replace_text：路径、当前expected_sha256、唯一old片段和new片段均由模型提出；
只有版本匹配、旧片段唯一时替换，仍限制在工作区允许的文本文件内。小修改无需重新输出整个文件。
相同内容写入不落盘，返回changed=false与提示；连续两轮无变化写入停止并保留记录。
两个有效修改或有效修改后停滞时执行程序检查点，并标记上次错误是否对应当前文件版本。
每个新运行保存initial-workspace，来源验证可重放整文件写入与局部替换。

```bash
cd ~
unzip -o final-project-desktop-step13.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

通过后，在原开发tmux会话只运行一次续修，不从正式旧成品重新生成：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_d01 --stage window-snap \
  --resume-run 20261217T173306940821Z-ac6d902d \
  --repair-note '贴靠并排和恢复此前已通过。app.js的拖动排除条件会把window-titlebar自身也排除，导致全部拖动失效；只应排除按钮控件，保留标题栏拖动、边界限制及已通过的贴靠功能。小范围修复优先replace_text，不要重复输出相同整文件。' \
  --request-timeout 600 --max-output-tokens 1536 --max-seconds 2400 \
  2>&1 | tee "traces/console/d01-window-snap-resume-$(date -u +%Y%m%d-%H%M%S).log"
```

程序会先重验旧失败工作区，再让本地模型修复；启动时旧问题重现一次属预期。
成功应为D01-window-snap、passed、acceptance_passed=true及product_commit；
原失败状态不改写，旧来源工作区不改动。失败或无进展则保留新Trace，不反复重新生成。
源码记忆完整时工具现在为write_file、replace_text、run_check；同版失败时移除run_check。
本地62项测试通过，真实写入历史的离线策略重放通过；未在DGX生成修复或执行本次浏览器验证。
详细记录见dev-log/2026-12-18-snap-drag-repair.md。

## 2026-12-18回传：窗口控制续修通过

运行20261217T170140354008Z-aafc8e3c已passed并自动发布，正式提交为
902f7ec13c87c577751aece4009e5cdfbc9b045d。原始失败运行不改写。
本次3次模型请求、2次模型工具、7次程序读取、1次程序检查点，约164.67秒；
属于有人提供定位提示的断点续修，不是从零开发全部功能，也不是同负载性能复测。
成功Trace/截图尚待本地核对。详情见dev-log/2026-12-18-window-controls-success.md。
当前阶段不需要再次finalize或重复生成；下一步补左右贴靠及完整D01回归。

## Step14：D02共享虚拟文件系统（2026-12-18）

Step13按组员终端回传已通过，运行20261218T062420626140Z-43712e0c，
product_commit=019af094bbb84547898542dacb224f452433cd1f；本次完整成功包尚待核对。
直接在该正式成品上增量开发，不再次finalize，不从旧失败窗口工作区启动D02。

本轮由本地模型实现window.Desktop.fs的目录/文本读写和localStorage持久化。
保留现有窗口功能，文件管理器、记事本内容区暂可保持占位；应用UI在下一阶段接入。
新增数据接口检查器先回归完整D01，再执行真实fs API测试及刷新、错误与删除检查。
它不能代替后续应用的用户点击验收。数据与错误的原始返回写入check-NNN/result.json，
刷新前后虚拟文件快照与浏览器Trace也保留在该验收目录。

把final-project-desktop-step14.zip上传到服务器家目录，在终端B执行：

```bash
cd ~
unzip -o final-project-desktop-step14.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应70项测试通过；这是Harness离线检查，未调用模型或执行本轮真实浏览器验收。
上传包不含product、.git、traces、环境或模型；保留服务器成品与旧Trace。
测试通过后，先做一次不生成代码的预检：

```bash
python -m harness.context_smoke --stage filesystem
```

应status=context_preflight_pass。它会保留独立Trace、读取实际成品并调用/tokenize；
不清空数据、不修改正式product。若失败先查看stop_reason，不继续开发命令。
预检通过后，在已有tmux开发终端只启动一次（vLLM服务终端保持运行）：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage filesystem \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d02-filesystem-$(date -u +%Y%m%d-%H%M%S).log"
```

run_task复用原编码循环，旧run_d01仍兼容。新阶段会先由程序读取已有源码并验收；
如果尚无Desktop.fs，初始检查在filesystem_api_present失败是预期，它会进入模型开发。
模型实际写入/修复后必须验收通过，才发布到正式product并提交Git。
初始D01回归若失败则是实际旧功能问题，不能当作预期缺接口而忽略。

结果位于traces/d02-filesystem/<运行ID>/summary.json：
task=D02-filesystem、status=passed、acceptance_passed=true且有product_commit时继续下一阶段。
重点看最后一次check-NNN/result.json中的current_step、checks、api_calls及error。
失败/预算不足时保留本轮Trace和workspace，不反复从正式旧成品重跑；后续可按本阶段
--resume-run <本轮运行ID>续修，原始记录和来源验证都保留。
本轮不需要--resume-run 20261218T062420626140Z-43712e0c，该编号属于上一阶段。

本地70项离线测试通过，尚未在DGX执行D02生成或浏览器验收。改动详见
dev-log/2026-12-18-filesystem-preparation.md，Step13记录见dev-log/2026-12-18-window-snap-success.md。

## Step14修复：保留已生成fs.js并续修

运行20261218T064710924281Z-c61b114b在写出4695字节fs.js后被客户端32KB源码上限拦截。
这不是服务端token超限的证据，也没有本轮功能已通过的证据。原失败和工作区保留。
历史消息裁剪目标仍为32KB；完整版本化源码改用128KB防异常上限，之后仍必须通过
服务端/tokenize的实际token校验（输入+输出预算+512余量），不能绕过模型容量限制。

上传final-project-desktop-step14-fix.zip到家目录，执行：

```bash
cd ~
unzip -o final-project-desktop-step14-fix.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应75项通过。然后预检本次未发布的工作区：

```bash
python -m harness.context_smoke \
  --stage filesystem \
  --resume-run 20261218T064710924281Z-c61b114b
```

应status=context_preflight_pass，source_paths应包含fs.js，
resume_source_run应与本次失败ID一致。它验证来源、读取副本、调用/tokenize，不生成或发布成品。
若仍报context_token_limit，先发完整预检输出，不继续增加重试或扩大服务资源。

通过后，在已有tmux开发终端执行一次：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage filesystem \
  --resume-run 20261218T064710924281Z-c61b114b \
  --repair-note '上轮因Harness源码字节限制终止；保留已生成fs.js，检查页面是否引用该文件、Desktop命名空间是否保留；依据真实验收补齐接口，仅做必要修改。' \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d02-filesystem-resume-$(date -u +%Y%m%d-%H%M%S).log"
```

旧运行不改写；本次从含fs.js的工作区复制后增量修复。只有当前版本验收通过才发布。
如初始仍缺接口，模型应检查实际脚本加载与实现，不能把文件存在等同功能正确。
本地75项离线测试通过；实际远程结果待运行。详见dev-log/2026-12-18-filesystem-source-budget-fix.md。

## Step15：文件管理器与记事本联动

D02按组员终端回传已通过：20261218T065944355865Z-8c2f4b82，提交
9ec7081e3ebafbe8db0574fd28f7e6632512ce42。完整原始包仍待归档，本次不独立宣称复跑验证。
下一阶段直接从该正式product增量开发，不使用D02的运行ID作为跨阶段--resume-run。

files-notes只完成文件管理器/记事本真实UI联动；终端、计算器与桌面设置留待后续。
包括UI创建目录/文件、双击打开、编辑保存、另存路径、关闭重开、刷新读取、错误反馈与删除。
固定检查器先回归完整D01+D02，再执行真实点击/输入；共享fs只读核对，不替代UI写入。

上传final-project-desktop-step15.zip到服务器家目录，然后在终端B执行：

```bash
cd ~
unzip -o final-project-desktop-step15.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应83项离线测试通过。上传包不含product、.git和traces，保留当前成品与历史。
然后预检新阶段的源码上下文（不生成产品，不做浏览器功能验收）：

```bash
python -m harness.context_smoke --stage files-notes
```

应status=context_preflight_pass。本阶段初始只读集成HTML、样式和新应用文件；
windows.js/app.js/resize.js/snap.js/fs.js若存在，列在not_preloaded_paths，
仍有真实文件哈希并可read_file按需读取，未伪装为已观察源码。
每次真正生成前仍另做/tokenize容量检查；不是对已有源码进行无记录摘要或伪造。
若预检失败先保留输出，不继续开发或重复重启服务。

通过后在原tmux开发终端启动一次，保持vLLM终端运行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage files-notes \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d03-files-notes-$(date -u +%Y%m%d-%H%M%S).log"
```

初始检查若checks已含d01_d02_regression_passed，随后在files_controls_present因缺少新界面
控件失败，属于本轮尚未开发的预期状态，会继续让模型开发；旧D01/D02回归失败则不能忽略。
本轮要求目录/文本新建、编辑保存、共享读取等在UI真正可用后才通过。
成功结果在traces/d03-files-notes/<新运行ID>/summary.json：
task=D03-files-notes、status=passed、acceptance_passed=true、有product_commit。
最后一次check-NNN/result.json含ui_actions、只读api_calls、error_feedback和具体失败步骤；
同目录保存截图、刷新前后虚拟文件及browser-trace.zip。

如果失败或预算不足，不从旧正式成品反复重跑；保留新Trace，再以本阶段运行ID续修。
本地83项离线测试通过，未在本地或DGX生成本轮应用，未执行本轮真实浏览器UI验收。
改动见dev-log/2026-12-18-files-notes-preparation.md，D02回传记录见
dev-log/2026-12-18-filesystem-success.md。

## Step15续修：从已生成界面修复记事本保存

运行20261218T072215722338Z-f9c31eca已通过旧模块回归与UI创建目录/文件，
最后停在记事本保存后的共享fs内容核对，随后达到16次模型请求预算。
初次界面实现保留在本轮workspace/product，正式product未发布本次未通过的版本。
本次仅files-notes阶段移除重复list_files声明；每轮仍提供真实完整文件清单与哈希，
read_file仍可用，不修改product实现、不改测试标准、不把原失败改成通过。

上传final-project-desktop-step15-fix.zip到家目录后执行：

```bash
cd ~
unzip -o final-project-desktop-step15-fix.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应84项离线测试通过。再验证本轮未发布工作区（不能只检查旧正式成品）：

```bash
python -m harness.context_smoke \
  --stage files-notes \
  --resume-run 20261218T072215722338Z-f9c31eca
```

应status=context_preflight_pass，source_paths应包括files.js。失败先保留完整输出。
通过后在原tmux开发终端执行一次：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage files-notes \
  --resume-run 20261218T072215722338Z-f9c31eca \
  --repair-note '保留已有files.js和界面。旧模块回归及UI创建目录文件已通过，最后卡在记事本点击保存后共享fs内容不一致。先核对保存按钮绑定、当前路径、编辑框取值及fs.writeFile参数和错误反馈；需要时新增独立notes脚本并接入页面。依据当前真实验收增量修复，不重写窗口或文件系统；文件清单已在file_progress.files，勿重复列目录。' \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d03-files-notes-resume-$(date -u +%Y%m%d-%H%M%S).log"
```

初始检查可能重现同一保存错误，然后进入模型续修；这不是新的成功结果。
最终仍需status=passed、acceptance_passed=true和product_commit。
若继续失败，请保留最后check-NNN/result.json、工作区index.html/files.js及实际notes脚本，
与本轮summary.json一起提供；不能只依据截断的终端错误反复猜测。
本次修改与原始观察见dev-log/2026-12-18-files-notes-resume.md。

## Step15第二次续修：只修复文件管理器重名创建

完整诊断包已核对：20261218T074400431456Z-3164bbbc的notes.js已让保存、重开及另存联动通过。
当前卡在“新建同名文件”：files.js的createItem直接writeFile(target, '')，将已有正文清空，
却反馈已创建。新建应先查重，记事本的正常覆盖保存语义必须保留；窗口/文件系统无需重写。
完整Trace中，真实错误和styles.css完整源码都已给模型，但模型循环读取CSS最后一行。
本次files-notes阶段把read_file声明限定到尚未完整提供的文件，完整源码仍在source_memory；
未读依赖可按需读取，文件版本变化后会重新开放。所有原始记录与测试标准保留。

上传final-project-desktop-step15-fix2.zip到家目录：

```bash
cd ~
unzip -o final-project-desktop-step15-fix2.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应87项离线测试通过。先预检这次含notes.js的工作区：

```bash
python -m harness.context_smoke \
  --stage files-notes \
  --resume-run 20261218T074400431456Z-3164bbbc
```

看到context_preflight_pass后，在原tmux开发终端执行一次：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage files-notes \
  --resume-run 20261218T074400431456Z-3164bbbc \
  --repair-note '保留notes.js与现有界面：保存、关闭重开、另存及刷新联动已通过。完整检查确认下一处错误是新建同名会议.txt时，files.js的createItem直接向已有路径写空串，覆盖了正文并显示成功。新建前通过当前目录列表检查重名，存在则明确报错并保留原文；不要改动fs.writeFile正常覆盖保存的语义。优先对files.js局部替换，随后执行完整验收。CSS与此故障无关，已提供的完整源码直接使用，不重复读取末行。' \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d03-files-notes-duplicate-repair-$(date -u +%Y%m%d-%H%M%S).log"
```

初始检查重现重名错误后进入修复；新运行只有实际验收通过才发布。
成功仍为task=D03-files-notes、status=passed、acceptance_passed=true和product_commit。
包不含product/.git/traces，不覆盖已生成应用与旧记录。改动和验证范围见
dev-log/2026-12-18-files-notes-duplicate-diagnosis.md。

## Step16：虚拟终端与计算器

files-notes按组员终端回传已通过：20261218T080713846240Z-b3e3cd51，提交
651aa0dc2c18f470405cec85c0d272b71f2eb61c。本次只需从该正式product开始新阶段，
不再使用files-notes的运行ID作为跨阶段--resume-run，不重复finalize。

本轮补terminal/calculator应用：8个虚拟文件命令、与记事本/文件管理器共享文本、
计算器按钮和四则输入、错误反馈/恢复、新窗口拖动/缩放/最小化/恢复/贴靠/重开。
先完整回归旧D01/D02/files-notes，再执行新应用真实UI操作；共享fs仅用于只读内容核对。
本轮不是设置/主题/壁纸或官方评测，不使用真实Shell或任意JavaScript处理用户输入。

上传final-project-desktop-step16.zip到家目录，终端B执行：

```bash
cd ~
unzip -o final-project-desktop-step16.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应95项离线测试通过；包不含product/.git/traces，不覆盖已生成应用或历史。
再预检当前成品与新阶段任务：

```bash
python -m harness.context_smoke --stage terminal-calculator
```

应context_preflight_pass。source_paths初始主要包含HTML/样式，已完成的窗口/fs/files/notes
实现列在not_preloaded_paths但保留真实哈希，可按需读取；不重复读取完整源码。
若预检失败先保留完整输出，不继续开发。通过后在原tmux开发终端启动一次，vLLM保持运行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage terminal-calculator \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d03-terminal-calculator-$(date -u +%Y%m%d-%H%M%S).log"
```

初始程序检查若previous_apps_full_regression_passed后因找不到terminal启动入口失败，
属于本轮尚未开发的状态，随后继续模型开发；旧模块回归失败则是需处理的真实问题。
成功为task=D03-terminal-calculator、status=passed、acceptance_passed=true且有product_commit。
原始记录在traces/d03-terminal-calculator/<新ID>/，最后check-NNN/result.json保存ui_actions、
terminal_commands、calculator_cases、window_controls、error_feedback和实际失败位置；
同目录保存刷新前后虚拟文件产物、截图和browser-trace.zip。

本地95项离线测试通过，尚未在本地或DGX生成/验证本轮应用；修改与范围见
dev-log/2026-12-18-terminal-calculator-preparation.md。
若失败，保留新工作区和最后完整result.json；按本阶段新ID续修，不从旧成品反复生成。

## Step16首次运行后：先验收最后候选，不重复生成

20261218T084021174132Z-8fad5342在生成terminal.js/calculator.js后出现跨应用UI超时，
最后又修改app.js，但该版本尚未检查；下一轮因14351+1536+512>16384预检停止，
未提交第14次生成。此时先用已有收尾入口检查最新候选，无需新包或重启服务：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.finalize_d01 \
  --stage terminal-calculator \
  --source-run 20261218T084021174132Z-8fad5342 \
  2>&1 | tee "traces/console/d03-terminal-calculator-final-check-$(date -u +%Y%m%d-%H%M%S).log"
```

名字沿用finalize_d01，但通过--stage会选择D03-terminal-calculator完整检查。
验证来源后复制候选；通过才发布并提交，失败不覆盖正式成品。此命令llm_calls=0，
不是重新生成，不需要扩大模型上下文。成功应为status=passed、acceptance_passed=true、
published=true和product_commit，原Agent失败记录不改写。
若acceptance_failed，请提供新Trace的check-001/result.json及候选源码再定位，
不要依据截断输出盲目修复或只降低安全余量。
详情见dev-log/2026-12-18-terminal-calculator-context-stop.md。

## Step17：程序坞、主题与背景持久化

D03最后候选按组员回传已由人员触发的完整验收通过并发布：
20261218T090259150800Z-9c43059f，提交ae2f284120494b06802ab43d1bb53f29f799e66c。
这次llm_calls=0，原Agent上下文预检错误记录保留，不把人工收尾改记成自主成功。
新阶段直接从当前正式product开始，不能跨阶段使用原D03运行ID续修。

D04在现有四应用上增加程序坞的真实运行状态、最小化恢复，以及设置面板中的light/dark、
blue/sunset CSS背景，刷新后保留。先完整回归旧模块，再操作程序坞和设置，并检查真实
计算样式、遮挡关系和三应用文件链路；不把属性修改或截图当成官方评分。

上传final-project-desktop-step17.zip到服务器家目录，终端B执行：

```bash
cd ~
unzip -o final-project-desktop-step17.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
```

应103项离线测试通过。包不含product/.git/traces，不覆盖当前成品和原始历史。
然后预检正式成品与新任务：

```bash
python -m harness.context_smoke --stage desktop-settings
```

看到context_preflight_pass后，在原tmux开发终端启动一次，vLLM服务保持运行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage desktop-settings \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d04-desktop-settings-$(date -u +%Y%m%d-%H%M%S).log"
```

初始检查通过previous_desktop_full_regression_passed后因缺少dock等新元素失败属于待开发状态，
随后继续模型开发；旧模块回归失败则需根据具体错误处理。程序仍限制真实token容量，
不盲目扩大模型服务资源。如果最后有尚未验收的修改又因预算停止，先保留候选和原始结果。

成功为task=D04-desktop-settings、status=passed、acceptance_passed=true且有product_commit。
原始记录在traces/d04-desktop-settings/<新ID>/；最后check-NNN/result.json含ui_actions、
dock_states、focus_checks、appearances、只读api_calls与实际失败位置，验收目录保存
四张外观截图、刷新前后虚拟文件和browser-trace.zip。
本地103项离线测试通过，尚未执行本轮真实DGX生成或浏览器验收。
改动见dev-log/2026-12-18-desktop-settings-preparation.md。
本组D01-D04通过后仍需人工检查效果、归档、官方统一评测与优化对比，不能称整份期末作业已完成。

## Step17续修：设置入口遮挡与缺失控制脚本

完整材料已确认：theme.css把设置按钮放到右上角并设为z-index:10000，挡住右贴靠files窗口
的最小化按钮；check-008明确报告settings-toggle拦截点击。HTML还引用了不存在的settings.js。
保留当前dock.js、theme.css和四应用，把设置入口移到任务栏预留位置，补设置交互与持久化。
诊断见dev-log/2026-12-18-desktop-settings-diagnosis.md；不需要新上传包。

先在原服务器环境预检该失败工作区：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m harness.context_smoke \
  --stage desktop-settings \
  --resume-run 20261218T094935044622Z-c2d9e8f7
```

看到context_preflight_pass后，在原tmux开发终端执行一次：

```bash
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage desktop-settings \
  --resume-run 20261218T094935044622Z-c2d9e8f7 \
  --repair-note '完整材料确认两处问题：theme.css中settings-toggle-wrap位于右上角且z-index为10000，挡住右贴靠files窗口的最小化按钮。把设置入口移到taskbar预留位置并调整容器定位，面板在任务栏上方展开，保留默认关闭，确保不遮挡窗口控件。HTML引用settings.js但文件不存在，请创建该脚本，补齐面板开关、主题和背景切换、独立localStorage保存恢复，不清空虚拟文件。保留dock.js、现有样式和四应用，仅做必要修改后完整验收；不要用强制点击或放宽测试绕过遮挡。' \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/d04-desktop-settings-resume-$(date -u +%Y%m%d-%H%M%S).log"
```

初始检查将重现遮挡后进入续修，原运行和正式成品保留；通过才发布提交。
本次只更新本地诊断/说明，没有修改网页实现或固定验收。实际远程修复结果待运行。

## D01-D04功能阶段通过后的成品归档

D04按组员终端回传通过，运行20261218T104625236066Z-c343a577，提交
0da8fc4bf13d8b6df28cee20876df19a413ea211；当前成功Trace、正式成品和截图待本地复核。
这表示本组固定功能验收已有通过记录，后续仍需人工复核、统一评测、优化对比和报告演示。
不把已通过部分反复从零生成，也不把人员续修和事后发布写成全程无人工介入的成功。

在服务器项目根目录导出当前Git历史，再打包当前成品和最后成功运行用于复核：

```bash
cd ~/final-project-desktop
git bundle create desktop-main-history.bundle --all
git bundle verify desktop-main-history.bundle
tar \
  --exclude='*.zip' \
  --exclude='__pycache__' \
  -czf desktop-main-success-materials.tar.gz \
  desktop-main-history.bundle \
  product \
  traces/d04-desktop-settings/20261218T104625236066Z-c343a577
ls -lh desktop-main-success-materials.tar.gz
```

这是成品复核/备份材料，不是最终提交包。Git bundle保留仓库提交历史，当前Trace含原始调用、
验收JSON、截图和来源信息；诊断包跳过浏览器ZIP以减小体积，不删除服务器原始文件。
完整旧Trace与官方评测材料仍需保留，最终提交范围另按课程要求整理。

## 成品包独立复核（2026-12-18）

已核对用户提供的最后成功包：Git bundle完整、28次提交，14个product文件与0da8fc4...提交
及成功工作区逐字节一致；来源链和运行时源码可验证，最后7层固定检查全部passed且无页面/
控制台错误，文件刷新恢复和事件统计一致。审核目录为outputs/desktop-main-review，详见其中
成品核对记录.md与verification-result.json。本次没有改动product，没有本地浏览器复跑或官方评分。

截图显示界面是可操作的基础版，计算器按键和记事本编辑布局仍有展示改进空间。
后续保留本提交作功能基线，再接入统一评测、服务层流式指标与同负载优化对比。
课程OdysseyBench 5题已有odyssey-lite，可直接DGX运行；PROJECT_PLAN已修正平台描述。

## Step18：统一评测先接Odyssey-lite

已在本地准备办公任务工具、历史检索、流式原生工具调用和逐题运行器，保留现有桌面成品。
课程官方19个附件随step18上传包一起提供，固定源码版本且逐文件校验，不需要DGX重新联网下载。
Agent仅能访问准备后的单题资料，独立评分配置不进入工具或提示词。AppWorld下一阶段接入。

完整命令、Metrics口径与结果含义见docs/ODYSSEY_QUICKSTART.md。
Step18先安装requirements-office.txt，再运行当时133项测试与harness.office_smoke；协议通过后准备
odyssey-smoke-01并执行limit=1。model_completed不是答对，正式五题基线使用全新目录，
Agent结束后由操作员独立调用课程judge.py。不得复用已执行目录冒充新基线。
现已收到真实协议检查、单题小规模运行和五题基线：独立评分1/5通过，
两题模型正常结束、三题读取历史耗尽24次调用。详见dev-log/2026-12-18-odyssey-baseline-review.md。
详细修改记录见dev-log/2026-12-18-odyssey-adapter-preparation.md。

## Step19：Odyssey优化版复测

保持默认baseline策略，显式`--profile optimized`启用规划前历史检索、带相邻问答的检索、
真实证据持续缓存、历史限额与执行预算管理，以及通用median工具支持。
自动检索也计入原来的48次工具额度，不提高24次模型请求等原有总预算。
新目录`runs/odyssey-optimized-r1`运行同五题，独立评分后用操作员比较器核对固定条件。

完整上传、154项测试、五题运行、评分、比较与打包命令见
[优化版运行说明](docs/ODYSSEY_OPTIMIZED.md)。
本地测试与五题输入读取通过，真实优化版得分待DGX复测；AppWorld仍待接入。
修改文件记录见[Step19开发日志](dev-log/2026-12-18-odyssey-optimization.md)。

## Step20：规划失败恢复

优化r1官方评分2/5，另外三题因规划回复为空或截断而终止。新增优化模式的通用执行恢复，
在原预算内继续调用工具，并记录恢复来源及规划截断。156项本地测试通过。
下一次使用新目录odyssey-optimized-r2，命令见[复测说明](docs/ODYSSEY_PLANNER_RECOVERY.md)。

## Step21：AppWorld五题接入

Odyssey最终优化r2已官方5/5通过。AppWorld接入采用官方0.1.3.post1独立CPU环境，
复用本组流式推理客户端、预算、Trace与服务Metrics采样。模型生成Python交给官方
world.execute执行，完成状态与官方评分分别记录。固定五题由操作员独立判定。
两种配置比较工具观察分页上限10000/3500字符。164项本地测试通过，真实环境待DGX冒烟。
完整命令见[AppWorld运行说明](docs/APPWORLD_QUICKSTART.md)，修改见dev-log/2026-12-19-appworld-adapter.md。

## Step22：AppWorld成功率优先

基线与分页优化均为2/5。新增独立accuracy配置，使用持久执行记录、工作笔记及真实观察检索，
建议增加任务预算；先在与课程五题不重叠的dev子集验证，再按固定配置独立评测。167项本地测试通过。
完整命令见[成功率优先运行说明](docs/APPWORLD_ACCURACY.md)。

## Step23 AppWorld 复测

在 Step22 基础上增加 guarded 模式和独立的开发集、正式集运行入口。沿用原准确率版预算，记录循环提醒、暂缓动作及提交复核。详见[运行与结果回传](docs/APPWORLD_GUARDED.md)。

## Step24 AppWorld 预算管理与截断恢复

在 Step23 工程上启用 `--profile adaptive`。常规阶段沿用 guarded，接近预算上限或发生截断时调整提示并允许一次请求完成证据复核和提交。详见[升级、开发集验证和正式复测](docs/APPWORLD_ADAPTIVE.md)。

## Step25 AppWorld API 文档与认证恢复

新增 documented 模式，提供公开 API 名称目录、文档观察索引及认证/参数错误提示。开发集与正式集运行命令见 [Step25 运行说明](docs/APPWORLD_DOCUMENTED.md)。

## Step26 Shell 与实验材料核查

新增受控只读 Shell 命令工具、模型调用小测、服务进程内存采样与 Trace 清点。操作见 [第一阶段核查指南](docs/SHELL_MEMORY_TRACE.md)。

## 资料依据

- [课程期末项目仓库](https://github.com/BUAA-CI-LAB/Capstone-Project/tree/master/2026-capstone/final-project)
- 用户提供的《顶点课程期末大作业》PDF。
- [课程开发日志模板](https://github.com/BUAA-CI-LAB/Capstone-Project/blob/master/2026-capstone/final-project/开发日志模板.md)

模型名称、提交入口和截止时间以课程最新通知为准；远程验证范围按实际回传记录说明。
