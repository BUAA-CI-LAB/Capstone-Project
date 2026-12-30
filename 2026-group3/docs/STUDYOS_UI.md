# StudyOS 第二步：UI 优化运行说明（Step27）

## 范围及设计

从 0da8fc4 的 D04 成品增量开发，由 DGX 本地 Qwen 模型写入 product。新增两阶段任务、固定验收和源码预读策略。UI 视觉采用离线 CSS 渐变、统一配色、组件间距和可读性；产品不含任何人员预写的界面代码。此前的课程统一评测记录独立保留。

- ui-shell：现代桌面外观、真正可操作的四应用菜单、程序坞、窗口、主题及设置面板。
- ui-apps：文件管理器、记事本、终端、计算器布局及可读性，保留 ui-shell 及原四应用业务。

每阶段自动执行 D04 完整回归，新增 1280×800、1920×1080 浏览器检查及截图，S02-B 同时复查 S02-A。两个阶段验收进程上限各为120秒（原有阶段仍60秒）；模型单次等待、模型调用次数、工具数与总体时间独立受限。自动过关还需人工视觉复核。

### Step27-fix（首次实际运行后）

首次 ui-shell 运行 20261221T052525454053Z-5e3fdbe5 中，D01-D04 已通过，但新增菜单仍可见，模型随后在同一源码版本反复执行 ls/ls -la，最终 20 次模型调用耗尽预算，未发布。修复版在 UI 阶段保留最近 Shell 输出，并在同一产品版本重复等价命令两次时暂时隐藏 Shell 工具（修改文件后自动恢复），防止循环。原验收条件不变，菜单错误仍由模型修复。保留首次失败的 Trace，解压修复包后使用 --resume-run 20261221T052525454053Z-5e3fdbe5 从未发布工作区续修，避免丢失已生成 HTML。

### Step27-fix2（首次 ui-apps 运行后）

组员报告 ui-shell 续修已通过。ui-apps 运行 20261221T054825666700Z-d5a30b70 的初始 D01-D04 检查通过，记事本编辑器实际宽178px、可视高32px、内容区宽478px，未达到新增布局要求。随后模型反复发出 write_file，因参数字段不匹配被拒绝（截图无法确定具体字段）。工具现在返回应有、实际、缺少及多余字段；UI 阶段对失败写入工具下一轮使用同名的原生工具强制选择并加入准确错误提示，连续三次同一写入工具参数失败则停止保留Trace。严格参数验证及浏览器验收均保留。此变更属于 Harness 运行策略修复，未变更 product 或旧评测结果。

## 1. 上传解压

将 final-project-desktop-step27.zip 上传到服务器家目录。确认此前 Step26 及 Step26-fix 已安装。终端 B：

```bash
cd ~
unzip -o final-project-desktop-step27.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -p test_studyos_ui.py -q
python -m harness.run_task --help
git status --short -- product
```

预期 4 个新增单元测试通过，help 中出现 ui-shell 与 ui-apps，product 无未提交变化。包只有 Harness、两份任务、文档和测试，没有 product、模型、Trace 或环境。

## 2. 确认本组服务

终端 A 保持已启动的本组 8103 服务。终端 B 检查：

```bash
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8103/v1/models
```

预期模型 ID 为 group3-desktop-fp8，使用原有 16,384 上下文。如连接拒绝，按已有本组部署方法启动一次；不要操作其他组服务。

## 3. 第一部分（建议在 tmux 中运行）

如尚未进入 tmux，可使用 tmux new -s studyos-ui，若该会话已存在则 tmux attach -t studyos-ui。Ctrl+B 再按 D 可脱离会话，后台实验继续。不要同时运行相同产品的另一阶段。

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
mkdir -p traces/console
set -o pipefail
python -m harness.run_task \
  --stage ui-shell \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-calls 20 --max-tools 50 --max-seconds 3600 \
  2>&1 | tee "traces/console/s02-ui-shell-$(date -u +%Y%m%d-%H%M%S).log"
```

起始验收常会因尚未实现的新菜单或品牌而失败，这是初始检查；最终 summary 必须 status=passed、acceptance_passed=true 并有实际 product_commit。若失败保存 Trace 并反馈最终 summary、最近一次 check-*/result.json；不要修改测试或直接手改 product。根据错误决定使用 --resume-run 本轮编号 及 --repair-note 续修。

## 4. 第二部分

第一部分成功发布后，在同一终端执行：

```bash
python -m harness.run_task \
  --stage ui-apps \
  --request-timeout 600 \
  --max-output-tokens 1536 \
  --max-calls 20 --max-tools 50 --max-seconds 3600 \
  2>&1 | tee "traces/console/s02-ui-apps-$(date -u +%Y%m%d-%H%M%S).log"
```

最终同样需要 status=passed 与 acceptance_passed=true。失败时保留本轮工作区并续修同一阶段，正式 product 仍是此前通过版本。

## 5. 完整验收及打包

两轮通过后，可独立对正式 product 做一次额外 UI 验收（不调用模型），并打包：

```bash
check_dir="traces/studyos-ui-final-$(date -u +%Y%m%d-%H%M%S)"
python -m harness.check_ui_apps --product product --output "$check_dir"
git log -5 --oneline -- product
git status --short -- product
tar -czf "$HOME/studyos-ui-materials.tar.gz" \
  product traces/s02-ui-shell traces/s02-ui-apps "$check_dir" \
  traces/console/s02-ui-*.log
```

在 VS Code 远程文件浏览器下载 studyos-ui-materials.tar.gz。检查各阶段 summary.json、check 最终 result.json、各分辨率下的 PNG、浏览器 Trace 和模型/工具记录。若额外验收失败仍保留结果先定位，再决定续修。截图供成员评价界面整体品质，再进入资料管理开发。使用共享 DGX 完成当天实验后按原流程关闭本组服务。
