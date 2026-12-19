# Step23 AppWorld 复测

适用于已经跑完 Step22 的第三组 DGX 工程。上传增量包到家目录，保留原有 AppWorld 数据、虚拟环境及本组 vLLM 服务。终端 A 已启动服务时无需再次启动。所有后续命令在终端 B 执行。建议在 tmux 内操作，可用 `tmux new -s aw23` 新建会话，断线后用 `tmux attach -t aw23` 恢复。

## 1. 升级和检查

```bash
cd ~
unzip -o final-project-desktop-step23.zip -d ~
source ~/venvs/appworld-capstone/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -p 'test_appworld.py' -q
curl -fsS --max-time 10 http://127.0.0.1:8103/v1/models
```

确认 21 项 AppWorld 离线测试显示 OK，服务列表含 group3-desktop-fp8。升级包只覆盖 Step22 的五个源码或测试文件以及 README.md，其他均为新增文件。若服务器手动改过这些文件，先保存差异。首次运行前沿用原项目的 Git 记录流程，要求暂存区和 product 无未提交修改。

## 2. 先跑开发集

```bash
python -m evaluation.run_guarded dev
```

固定取官方 dev 列表中最先出现的三个不同场景各一道，排除课程场景。三个场景与之前的两题样本组成有差别，不直接比较百分比。脚本生成 capstone_group3_devmix3，通过官方接口评分并导出数据。终端最后应出现 Official dev 和 Return archive。观察状态、模型请求错误、guard_counts 和官方分数。若反复 stalled、没有任何有效复核或发生基础设施错误，先保留日志和开发包查原因。开发集只用于验证流程和改进通用策略。

## 3. 冻结配置后跑正式五题

```bash
python -m evaluation.run_guarded course
```

正式集沿用 capstone_group3_fixed。每次完整运行五题，按该次官方结果报告，保留失败记录。两次命令都在本机端口 8103 检查服务，使用 guarded、温度 0、关闭思考。每题最多 48 次模型请求、72 次工具尝试、3600 秒，单次请求 600 秒，输出上限 2048 token。运行与模型计时分离，评分以 appworld evaluate 的输出为准。

## 数据与异常处理

默认根目录为 ~/appworld-capstone。两个回传包分别为项目目录下的 appworld-guarded-dev-r1-results.tar.gz 与 appworld-guarded-r1-results.tar.gz。脚本只打包导出数据，原始会话、执行代码、详细评分和模拟账号信息留在服务器。给小组传结果时请只发送这两个回传包。

运行标签分别为 appworld-guarded-dev-r1 和 appworld-guarded-r1。原始记录在 runs/标签，终端日志在 traces/console/标签.log，导出文件在 runs/标签-export。服务仍在运行才能生成新结果。不要用同一标签覆盖旧数据。需要独立新一轮时加 --trial r2，并保留之前的结果。

如果模型已跑完、只是评分或导出中断，检查 runs/标签/summary.json 与 tasks.jsonl 是否完整。以下以正式集为例，只执行尚未完成的步骤，开发集替换标签和数据集名。

```bash
export AW_ROOT="$HOME/appworld-capstone"
label=appworld-guarded-r1
dataset=capstone_group3_fixed
appworld evaluate "$label" "$dataset" --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" --label "$label" --output "runs/$label-export"
tar -czf "$label-recovered-results.tar.gz" "runs/$label-export"
```

## 解读记录

- repeat_warnings 是重复信号次数。检查最近 1 至 3 个动作构成的周期是否重复两遍，比较 Python 语法结构、工具状态和完整可见输出。仅有 token 数相同不触发。首次发现时缩短近期对话并提示更换策略。下一次相同重放会被暂缓，代理可读取变量或查询状态。未打印的内部状态仍可能变化，检测有误判风险。
- deferred_calls 包含重复重放、未复核的完成请求及混合提交。暂缓动作计入工具预算，未送交 Python 执行，单独统计。连续三次暂缓且未改换动作时终止该题并记 stalled。
- submission_reviews 是通过引用检查的复核次数。模型须用 review_submission 给出核对说明及成功的观察编号，包含最近一条 Python 记录。再次执行 Python 后需重新复核。有效引用不能证明模型的结论正确，model_completed 也不能替代官方通过标志。
- 自动附带近期执行摘要和较早的变量、API 及观察编号，完整原始记录仍在本组 DGX。按任务独立初始化。没有增加特定题目的解法或修改官方评分器。
