# 统一评测第一部分：Odyssey-lite 五题

本版本只接入Odyssey-lite，AppWorld尚未接入。桌面product保持功能基线0da8fc4...，
新工具只读写官方准备的单题testbed，不修改桌面成品。

## 来源与运行边界

课程仓库版本固定为6937df668d08914e15364cb5beb08444130f3055。
vendor/odyssey-lite含原始19个文件（602745字节），逐文件Git blob SHA校验，未修改课程材料，
同时保留OdysseyBench与OfficeBench许可证。config/odyssey_sources.json记录路径、大小与哈希。
第三方原始材料由操作员准备器使用；Agent只拿task.json、chat_history.json与testbed。
评分配置留在官方kit中，不提供给Agent；Agent没有任意Shell/Python执行或外部邮件发送能力。
独立judge.py在Agent退出后运行，结果不反馈给同轮Agent。

来源：[课程说明](https://github.com/BUAA-CI-LAB/Capstone-Project/blob/master/2026-capstone/final-project/README.md)、
[Odyssey-lite说明](https://github.com/BUAA-CI-LAB/Capstone-Project/blob/master/2026-capstone/final-project/odyssey-lite/README.md)。

## 1. 上传与依赖

上传final-project-desktop-step18.zip到服务器家目录，终端B：

```bash
cd ~
unzip -o final-project-desktop-step18.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m pip install -r requirements-office.txt
python -m evaluation.prepare_odyssey --check
python -m unittest discover -s tests -v
```

依赖只有openpyxl、python-docx、pypdf，不安装或升级torch/vLLM，不要求新模型或Office软件。
依赖检查应列出三个版本。Step18原版为133项测试；Step19含优化版时为154项，均应OK。
优化版复测见[ODYSSEY_OPTIMIZED.md](ODYSSEY_OPTIMIZED.md)。第三方kit已随包附上，准备器验证已有文件后直接用，
不需要DGX联网下载课程数据。已有文件如哈希不符会报错，不静默覆盖。

## 2. 先验证流式原生工具调用

保持本组现有模型服务运行，使用原tmux开发终端：

```bash
python -m harness.office_smoke
```

预期status=protocol_pass、llm_calls=2、tool_calls=1；Trace在traces/office-protocol-smoke/。
两次真实流式请求：第一轮读随机生成的合成文本，第二轮原样回复真实工具内容。
这是协议测试，不是官方题目或分数。失败先保留末尾输出和Trace，暂不运行真实任务。

## 3. 准备全新测试空间，先尝试一题

```bash
python -m evaluation.prepare_odyssey \
  --workspace runs/odyssey-smoke-01/workspaces

mkdir -p traces/console
set -o pipefail
python -m harness.eval_odyssey \
  --workspace runs/odyssey-smoke-01/workspaces \
  --output runs/odyssey-smoke-01/agent \
  --limit 1 \
  2>&1 | tee "traces/console/odyssey-smoke-01-$(date -u +%Y%m%d-%H%M%S).log"
```

准备器生成全部五个原始题目目录，limit=1只执行按目录名排序后的第一题。
任务内先规划，再检索多日对话、读取文档、调用通用工具生成产物并核对。
默认每题24次模型请求、48次工具、每次2048输出token、600秒请求等待与2400秒任务预算。
每次生成前/tokenize实测容量；超限时仅裁掉最旧完整工具轮，保留工作笔记、任务和最新观察，
每次预检单独保存，不覆盖旧记录。LLM笔记明确标为模型笔记，不能当作已验证事实。

查看runs/odyssey-smoke-01/agent/summary.json和tasks.jsonl，以及对应Trace的summary/events/产物。
model_completed只表示模型结束执行，score/official_score仍为null，不能解释成答对。
error/timeout/parse_error/budget_exhausted如实保留；truncated_requests单独记录。
任务执行过会留下锁，不能在同一输入目录重跑。调试后新建odyssey-smoke-02等标签，
不使用桌面阶段的--resume-run，不拿上轮已修改文件当新基线输入。

## 4. 通路确认后再做正式五题基线

此步等一题结果人工检查后再执行；必须用新目录：

```bash
python -m evaluation.prepare_odyssey \
  --workspace runs/odyssey-baseline-r1/workspaces

python -m harness.eval_odyssey \
  --workspace runs/odyssey-baseline-r1/workspaces \
  --output runs/odyssey-baseline-r1/agent
```

全部Agent任务结束后，由操作员独立调用课程判定器：

```bash
python vendor/odyssey-lite/judge.py \
  --workspace runs/odyssey-baseline-r1/workspaces \
  --output runs/odyssey-baseline-r1/official-results.json
```

以official-results.json报告正式分数，保留五题完整工作目录、Agent结果、Trace与原始官方输出。
不要根据判定条件向模型添加专门的解题步骤；功能问题先定位后用新标签复测。
优化对比同样用全新输入目录，固定模型/任务/工具/解码等条件，只改变约定变量。

## Metrics口径

- 每次请求保存原始SSE、逐块到达时刻、合并响应、usage、请求ID、finish_reason与派生指标。
- TTFT为HTTP请求开始到第一块非空文本/工具名或参数/推理内容到达；另列content/tool首次到达。
  工具解析器可能缓冲内容，因此这是客户端可见到达口径，不等同vLLM服务端内部首token时刻。
- TPOT=(最后一块非空输出到达-第一块到达)/(completion_tokens-1)。usage缺失、token<=1或
  仅有一个非空块时为null，不伪造零值。ITL按内容块到达间隔，不声称逐token测量。
- 每题/metrics有before/after快照，metrics/每约2秒采样，index.jsonl记UTC/单调时间与错误。
  没采到峰值或端点失败不能当KV为0；累计计数须检查重启/负增量后才能算速率。
- Agent总耗时含模型、工具、预检、记录和监测；agent_output_tok_per_s使用整批墙钟，
  不是纯GPU解码吞吐。失败请求和失败任务必须连同功能分数分析，不能把失败变快当优化。
- P95/P99用nearest-rank；少量样本只作描述。原始间隔与时刻始终保留。

## 当前验证范围

本地133项离线测试通过。原始官方preparer已生成五题，本地PDF/Excel/ICS读取与历史结构
检查全部通过；没有本地模型请求，没有运行判定器，没有官方分数。
真实DGX流式工具兼容性和任务正确率必须由以上小测试和后续五题结果确认。
