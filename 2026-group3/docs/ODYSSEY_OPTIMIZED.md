# Step19：Odyssey优化版复测

本版本只优化办公任务Harness，桌面product、模型服务和原始基线目录不改。
AppWorld尚未接入。baseline默认保留原策略；启用本次改动必须显式加`--profile optimized`。
现有Step18上传包与服务器baseline Trace中的源码快照保留，用于精确回溯旧代码。

## 已知基线

odyssey-baseline-r1，源码b47d065cafa8a370e5dcf5ca5290b263f0b7a877，官方评分1/5。
总耗时1342.60秒，85次模型请求、126次工具、321090输入输出总token。
一题不查历史导致格式不符；三题逐条翻历史耗尽24次模型请求，未生成报告。
本次优化得分尚未测量，不能预填提高到多少，也不能把本地测试当官方成绩。

## 修改策略与比较边界

1. 规划前自动做三次通用历史检索，检索字段对所有题相同，没有题号、答案或专用操作步骤。
   按相关性和会话覆盖选取原文，保留发言人、日期、索引和相邻问答。
2. 自动缓存真实读取的历史与文档页。每轮给模型保留有来源、版本和续读偏移的证据视图，
   完整缓存保存在Trace/evidence-cache.json；旧工具轮次删去也不会清空此缓存。
3. 规划器先看证据及实际可用工具，再梳理用户要求；明确列顺序、文件名、显式日期等约束。
4. 历史工具合计最多12次（含三次自动检索），或只剩8次模型请求时停止开放历史工具。
   留出写文件、模拟邮件、读回核对和结束的机会，不能靠增加总额度取得更好结果。
5. 增加通用median计算支持，仅优化模式开启；原baseline保留旧工具行为。
6. 基于真实/tokenize容量检查保留最多两个最近工具轮次，必要时缩小证据视图；
   原文仍留Trace，视图裁剪有明确偏移和数量标记，不声称裁剪后仍完整。

这是一组检索、记忆和执行策略的组合优化。报告不能归因于某一个独立参数。
两版上限均为24次模型请求（含规划）、48次工具、2048输出token/执行请求、
600秒单请求、2400秒任务；规划输出上限仍384。自动检索也算在48次工具里，
Trace与汇总另列harness_tool_calls和model_tool_calls。

## 1. 上传与本地检查

上传final-project-desktop-step19.zip到服务器家目录。保留终端A现有vLLM，
在原来的tmux开发会话（终端B）执行：

```bash
cd ~
unzip -o final-project-desktop-step19.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop

python -m evaluation.prepare_odyssey --check
python -m unittest discover -s tests -q
curl --fail --silent --show-error --max-time 10 \
  http://127.0.0.1:8103/v1/models
```

预期154项测试OK、服务模型别名仍group3-desktop-fp8。没有新增第三方依赖，
不需要重装环境或重启模型。若服务未启动或测试失败，先保留错误，暂停真实评测。
压缩包不含product、runs、traces、模型或环境，不会覆盖现有产物及基线结果。

## 2. 新目录运行五题优化版

下面命令用于第一次optimized-r1；若已存在该目录，保留旧目录并统一换新标签r2，
不要删除重跑或在旧基线目录继续执行。

```bash
python -m evaluation.prepare_odyssey \
  --workspace runs/odyssey-optimized-r1/workspaces
```

看到准备完成后执行：

```bash
mkdir -p traces/console
set -o pipefail

python -m harness.eval_odyssey \
  --profile optimized \
  --workspace runs/odyssey-optimized-r1/workspaces \
  --output runs/odyssey-optimized-r1/agent \
  --max-calls 24 \
  --max-tools 48 \
  --max-output-tokens 2048 \
  --request-timeout 600 \
  --max-seconds 2400 \
  2>&1 | tee "traces/console/odyssey-optimized-r1-$(date -u +%Y%m%d-%H%M%S).log"
```

预期汇总profile为optimized，tasks_attempted为5。不要预设全通过；
model_completed仍只是模型结束，budget_exhausted等失败要原样保留。
三次自动history_search出现在每题第一次模型请求前是正常现象，origin=harness。
没有更改流式客户端/服务参数，上一步已通过的office_smoke无需重复。

## 3. 独立运行课程评分

整批Agent结束后再执行，包括有失败任务的情况也要判定实际产物：

```bash
python vendor/odyssey-lite/judge.py \
  --workspace runs/odyssey-optimized-r1/workspaces \
  --output runs/odyssey-optimized-r1/official-results.json
```

评分器在Agent外部运行。不要将评分内容送回同一轮Agent继续改答案，
也不要手动改测试产物。official-results.json是真实判定；agent/summary.json的official_score为空是正常设计。

## 4. 生成前后对比

```bash
python -m evaluation.compare_odyssey \
  --baseline runs/odyssey-baseline-r1 \
  --optimized runs/odyssey-optimized-r1 \
  --output runs/odyssey-comparison-r1.json
```

比较器只由操作员使用，读取已生成的执行记录和判定结果，不读取隐藏判定条件。
它检查任务、历史哈希、初始文件哈希、模型、地址和预算是否一致，
输出两版官方得分、逐题耗时/调用/token及客户端TTFT/TPOT。
fixed_conditions_match=true只表示上述条件一致，不表示优化成功，
也不能证明共享服务器的同时运行负载完全相同。
若出现false，保留JSON并检查差异，不直接下性能结论。

本轮每种配置只有一次，不能声称统计显著。若成功任务数或输出长度改变，
要结合产物与token解释耗时，不把少生成内容或失败更快当优化改善。

## 5. 打包返回

对比文件生成后执行：

```bash
tar -czf odyssey-optimized-r1-materials.tar.gz \
  runs/odyssey-baseline-r1 \
  runs/odyssey-optimized-r1 \
  runs/odyssey-comparison-r1.json
```

从VS Code下载家目录项目中的odyssey-optimized-r1-materials.tar.gz。
包内保留两版输入、实际输出、完整Trace、评分与对比。
若某一步报错导致缺少对比文件，先只打包两个run目录并保留终端错误，
不要创建空评分或空对比来补齐。

## 验证范围

154项本地测试通过（原133项加21项）。新增测试覆盖原文来源与会话边界、
证据持续保留/版本过期/真实读回、检索限额与预算、median、基线兼容、
模型循环与容量预检重试，以及独立对比时输入/额度变化检查。
五题原始输入的自动检索与全部文档读取已在本地验证通过，没有修改输入；
未调用本地模型或运行优化版官方判定。真实效果以DGX本轮结果为准。
