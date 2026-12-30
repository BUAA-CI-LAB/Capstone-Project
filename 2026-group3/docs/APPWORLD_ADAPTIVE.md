# Step24 AppWorld 复测指南

适用环境为已经运行过 Step23 的第三组 DGX 工程。保留旧结果。本包仅更新 Harness、评测入口、测试和文档。没有模型权重、官方任务数据、个人凭据、网页桌面或历史运行目录。如果服务器手工修改过这些脚本，先保存本组修改。

## 1. 上传并检查

将 final-project-desktop-step24.zip 上传至 group3 家目录。终端 A 保持本组已有服务，终端 B 建议在 tmux 内操作。若不在 tmux 中，可以先执行 `tmux new -s aw24`。掉线后用 `tmux attach -t aw24` 重新连接，避免重复启动实验。

```bash
cd ~
unzip -o final-project-desktop-step24.zip -d ~
source ~/venvs/appworld-capstone/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -p 'test_appworld.py' -q
python -m unittest discover -s tests -p 'test_stream_client.py' -q
curl -fsS --max-time 10 http://127.0.0.1:8103/v1/models
```

应看到 29 项 AppWorld 测试和 10 项流式客户端测试分别显示 OK，模型列表应含 group3-desktop-fp8。如果服务未连接，先检查终端 A。沿用已有 AppWorld 数据和虚拟环境，无需再次下载。旧的 Git 快照流程会检查暂存区和 product 是否有未提交变动。

## 2. 开发集验证

```bash
python -m evaluation.run_guarded dev --profile adaptive
```

程序选用三个独立的开发场景 capstone_group3_devmix3。终端末尾核对 Official dev 和 Return archive。开发集只用来检验流程和调整通用方法。查看状态、截断和恢复计数。如果出现连接错误、脚本异常或多题卡在复核，保留开发集包和日志，先排查再做正式评测。短任务可能不触发新策略。

## 3. 按原顺序复测固定五题

保持同一服务、代码和配置，在项目目录下运行。命令中的 run_guarded 是两版共用入口，务必保留 --profile adaptive。

```bash
python -m evaluation.run_guarded course --profile adaptive
```

脚本依次完成模型运行、官方评分、脱敏导出、压缩。以 Official course 和 official-results.json 为准。不同配置、不同轮次都保留整批成绩，不逐题拼接结果。终端 B 不需要手动执行 appworld evaluate。

## 4. 结果回传

两个文件都位于 ~/final-project-desktop，建议只回传这两个脱敏包。

- appworld-adaptive-dev-r1-results.tar.gz
- appworld-adaptive-r1-results.tar.gz

服务端保留 runs/标签、traces/console/标签.log 与 ~/appworld-capstone/experiments/outputs/标签。默认标签分别为 appworld-adaptive-dev-r1 和 appworld-adaptive-r1。不能覆盖已有标签。若需独立复现实验，在原命令末尾加 --trial r2。实验全部结束且本组无其他需求时，关闭本组服务。

若模型运行已经完整结束，仅评分或导出中断，先检查 runs/标签/summary.json、tasks.jsonl 和日志，再只补缺失的步骤。下例对应正式集，开发集要将 label 改为 appworld-adaptive-dev-r1，dataset 改为 capstone_group3_devmix3。导出目录已经完整存在时跳过导出。

```bash
export AW_ROOT="$HOME/appworld-capstone"
label=appworld-adaptive-r1
dataset=capstone_group3_fixed
appworld evaluate "$label" "$dataset" --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" --label "$label" --output "runs/$label-export"
tar -czf "$label-recovered-results.tar.gz" "runs/$label-export"
```

## 5. 与 Step23 对比

两版上限相同，每题最多 48 次模型请求、72 次工具尝试、3600 秒，每次模型请求最多等待 600 秒，最多生成 2048 token。温度 0，关闭思考。保留 Step23 的重复检测、执行记录和证据检查，原 guarded 入口仍可用。

当剩余模型请求或工具次数不超过 12、剩余时间不超过 300 秒，或上一次生成被截断时，后续请求进入收尾阶段。程序提醒模型复用变量、分段处理、避免大段复制原始数据，并按剩余预算提示优先验证缺口。截断后不执行任何片段，原始 SSE 仍留在服务器。缺失流结束标志的网络故障仍按请求错误记录。

模型可沿用两步提交，也可在收尾阶段选择 review_and_submit。该工具要求模型自己提供成功观察编号、核对说明和独立提交语句。通过原有检查后才把模型的提交语句交给官方环境，执行失败会保留失败记录。程序只验证证据引用和语句形式，无法保证答案正确。

summary.json 中 adaptive_counts 的含义如下。

| 字段 | 统计方式 |
|---|---|
| budget_phases | 进入收尾阶段的任务数，每题至多一次 |
| truncated_requests | 输出触及长度上限的请求数 |
| resumed_after_length | 截断后重新出现成功 Python 单元的次数。连续多次截断后的首次恢复计一次 |
| combined_submissions | 通过检查并尝试执行的合并提交次数，每次计一次模型工具调用、一次 Python 执行尝试，并单列复核 |

复测时同时比较整批通过率、耗时、模型调用、工具错误和 token。单轮差异可能受到共享设备负载等因素影响。
