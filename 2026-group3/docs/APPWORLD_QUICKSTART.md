# Step21 AppWorld 五题接入

课程第6、7页要求五个固定任务，本组使用官方 AppWorld 0.1.3.post1、本地 Qwen3.8-27B FP8 服务、自写 Harness。通过官方 `world.execute` 执行模型生成的 Python，实际模拟 API 状态由独立 `appworld evaluate` 判定。AppWorld 官方安装代码与数据由组员在 DGX 上下载。

参考：[课程说明](https://github.com/BUAA-CI-LAB/Capstone-Project/tree/master/2026-capstone/final-project)、[AppWorld v0.1.3.post1 文档](https://github.com/StonyBrookNLP/appworld/tree/v0.1.3.post1)。

## 1. 上传及安装

把 `final-project-desktop-step21.zip` 上传家目录。终端 A 继续运行已有 8103 模型服务。终端 B 使用原 tmux，会话中的命令如下。

```bash
cd ~
unzip -o final-project-desktop-step21.zip -d ~
cd ~/final-project-desktop
source ~/venvs/vllm/bin/activate
python -m unittest discover -s tests -q
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8103/v1/models
```

预期164项测试OK，模型别名 group3-desktop-fp8。AppWorld 旧版依赖 Pydantic 1，vLLM 通常使用 Pydantic 2，因此另建 CPU Python 环境以避免依赖冲突。AppWorld 的模型请求仍连接同一个现有 vLLM 服务。

```bash
deactivate
python3 -m venv ~/venvs/appworld-capstone
source ~/venvs/appworld-capstone/bin/activate
cd ~/final-project-desktop
python -m pip install -r requirements-appworld.txt
python -m pip check
appworld install
export AW_ROOT="$HOME/appworld-capstone"
mkdir -p "$AW_ROOT"
appworld download data --root "$AW_ROOT"
python -m evaluation.prepare_appworld --root "$AW_ROOT"
```

`prepare_appworld` 检查精确安装版本、各题在官方数据集中是否存在，并在 data/datasets 下创建课程专用的五题编号列表 capstone_group3_fixed.txt。仅检查编号和路径，不加载题目答案。应显示 status=ready。若下载中断或某一步失败，保留终端报错并先排查；数据安装时间受网络速度影响。

## 2. 环境与模型工具协议检查

```bash
python -m harness.appworld_smoke --root "$AW_ROOT"
```

使用独立的 dev world。操作员先做一次 API 文档读取检查，再由本组模型发起两个真实 native tool calls，在同一世界 Python 会话中赋值、读取并计算随机整数。预期 `status=protocol_pass`, `llm_calls=2`, `tool_calls=2`, `operator_probe_calls=1`。它验证真实执行、持续变量、工具协议与usage。该检查没有正式成绩。失败时先检查输出和原始worker.stderr.log。

## 3. 五题基线

```bash
mkdir -p traces/console
set -o pipefail
python -m harness.eval_appworld \
  --root "$AW_ROOT" --label appworld-baseline-r1 --profile baseline \
  --max-calls 24 --max-tools 48 --max-output-tokens 2048 \
  --request-timeout 600 --max-seconds 2400 \
  2>&1 | tee "traces/console/appworld-baseline-r1-$(date -u +%Y%m%d-%H%M%S).log"
```

依次执行五题，每道题单独初始化官方状态，记录执行代码、真实结果、HTTP流式数据与2秒周期Metrics。独立子进程的官方模拟时间不会改变Harness墙钟。max_tools计Python执行及旧结果页读取次数；一次Python cell可能调用多个模拟应用API，因此不能把工具次数直接理解为API次数。执行器检查实际complete_task状态；评分以官方判定为准。

整批结束后即使有失败题也执行独立评测。

```bash
appworld evaluate appworld-baseline-r1 capstone_group3_fixed --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" \
  --label appworld-baseline-r1 --output runs/appworld-baseline-r1-export
```

如初始化阶段失败而官方状态缺失，评分器可能报错。保留失败记录，检查环境问题后以新标签复测。不要复用失效世界。

## 4. 优化版五题

完成基线后，保持同一服务、任务、随机种子100、temperature=0、关闭思考、调用和输出预算，使用新实验名。两种配置仅改变每页工具观察的字符上限（baseline 10000，optimized 3500）。两版都提供 read_observation 续读工具，完整输出均保留在Trace中，模型能按编号取遗漏内容。这个比较检验减少工具上下文开销的效果，允许出现更多续读调用或成功率下降。无需针对固定题目调参或查看隐藏评分条件。

```bash
python -m harness.eval_appworld \
  --root "$AW_ROOT" --label appworld-optimized-r1 --profile optimized \
  --max-calls 24 --max-tools 48 --max-output-tokens 2048 \
  --request-timeout 600 --max-seconds 2400 \
  2>&1 | tee "traces/console/appworld-optimized-r1-$(date -u +%Y%m%d-%H%M%S).log"

appworld evaluate appworld-optimized-r1 capstone_group3_fixed --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" \
  --label appworld-optimized-r1 --output runs/appworld-optimized-r1-export
```

每个profile都应尝试5题，正式评分可能为0—5题通过。结合Odyssey基线及最终优化分别报告10题成功率和服务/Agent指标。两评测部分为独立批次，报告注明运行窗口、配置差异；不同批次共享服务器的竞争负载可能变化。课程要求算法优化前后各跑完整固定10题；AppWorld的优化为单独的工具输出分页实验，Odyssey的优化为历史检索与执行策略组合。

## 5. 保存结果并回传

```bash
tar -czf appworld-r1-results.tar.gz \
  runs/appworld-baseline-r1-export runs/appworld-optimized-r1-export
```

下载项目目录下 `appworld-r1-results.tar.gz`。导出包包含官方通过标志、批次和逐题统计、Trace事件元数据、请求ID和完整服务Metrics快照。原始模型请求/响应、实际执行的Python及工具结果留在 `~/final-project-desktop/runs/appworld-*-r1/agent/traces/` 下；官方数据库、评测详细记录、API日志留在 `$AW_ROOT/experiments/outputs/` 中。提交课程材料时依据课程要求处理原始运行记录，检查凭据，避免把解密的测试集目录、评分条件和数据库复制到公开仓库或回传包。模拟账号密码也可能出现在原始记录中，应在提交前复核脱敏；保留服务器原件。官方 test_normal/test_challenge 仅用官方得分和运行指标评估，详细评分条件不输入Agent，也不用于针对固定题调优。

## 本地验证范围

164项测试通过，包括原156项与新增8项AppWorld接口测试。核心执行循环通过模拟worker与模型的测试，官方接口以固定版本源码核对。实际DGX安装、数据下载、worker真实运行及官方成绩尚待上述步骤确认。全部原始评测数据在实际运行中生成。
