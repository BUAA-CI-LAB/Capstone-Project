# Step26 Shell、内存和 Trace 核查

在 Step25 工程上更新。Shell 工具在网页桌面的独立工作区提供真实只读系统命令。支持 pwd、ls [路径]、wc 文件、head 文件、tail 文件、grep 字面关键词 文件。通过参数数组启动本地工具，路径限定在 product 之内，禁用任意程序和任意选项，15 秒超时，标准输出与错误各最多返回 8192 字节。原有写文件与浏览器验收工具负责修改和验证。退出码、超时、输出、文件变化及耗时写入 Trace。

## 1. 升级

终端 A 保持当前模型服务。终端 B：

```bash
cd ~
unzip -o final-project-desktop-step26.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -p test_coding_tools.py -q
curl -fsS --max-time 10 http://127.0.0.1:8103/v1/models
```

本机 Windows 验证通过 188 项，1 项 DGX 原生命令测试跳过。服务器上原生 Linux 测试应实际执行。随后启动 Shell 协议小测，可与第 2 节内存采样同时进行。

```bash
python -m harness.shell_smoke
```

预期 protocol_pass，真实 grep 输出 2:needle。通过原有 Trace 机制保存流式请求、工具执行及服务指标。小测在新建工作区写入人工测试样本，正式 product 无改动。

## 2. 内存

终端 C（或新的 tmux 窗口）执行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
ps -u "$USER" -o pid,ppid,etime,args | grep -E '[v]llm serve|[V]LLM::EngineCore'
```

找到本组端口 8103 对应的 vllm serve 主进程 PID。将下面的 12345 替换为该 PID。

```bash
SERVICE_PID=12345
CHECK_ID=$(date -u +%Y%m%d-%H%M%S)
CHECK_DIR="serving/checks/phase1-$CHECK_ID"
mkdir -p "$CHECK_DIR"
python -m serving.sample_memory --pid "$SERVICE_PID" --seconds 300 --interval 2 --output "$CHECK_DIR/memory"
```

采样期间在终端 B 运行 Shell 小测。300 秒后自动结束，也可在终端 C 用 Ctrl+C 提前结束采样，保存结果。脚本只读取本组服务进程树。若已结束服务，PID 检查会失败，需要根据组员实际服务状态操作。

GPU 进程显存使用 nvidia-smi 的进程级报告，RSS/PSS 是 Linux 进程内存口径，DGX GB10 使用统一内存，三者不能相加。summary 中 max_* 是实测样本最大值。若 GPU 查询不支持，null 代表缺数据。此前评测的历史峰值不能由当前采样追溯，后续正式负载运行时同步采样；若原日志有内存信息则引用原记录。

## 3. 原始 Trace 清单

等待正在运行的实验结束后，在终端 C 执行：

```bash
cd ~/final-project-desktop
python -m evaluation.audit_traces --root . --output "$CHECK_DIR/trace-inventory.json"
git log -n 30 --format='%h %aI %s' -- product > "$CHECK_DIR/product-history.txt"
grep -hiE 'Model loading took|Available KV cache memory|GPU KV cache size|peak memory' serving/logs/*.log > "$CHECK_DIR/startup-memory.txt" || true
cp -a traces/shell-smoke "$CHECK_DIR/"
tar -czf "phase1-$CHECK_ID.tar.gz" "$CHECK_DIR"
```

inventory 检查原始 events.jsonl、manifest、summary、请求对应文件、请求数和工具数、服务采样、Git 成品历史及现有评分导出。缺失记录特别是旧小测和中断运行须逐项辨别。该脚本不修改原始记录。打包只包含上述核查目录及 Shell 小测的人工样本和模型 Trace，发送前确认无凭据。

保留服务器 traces、runs、serving/logs、AppWorld 原始实验输出以及 Git 历史。AppWorld 原始记录可能包含解密题目与模拟凭据，采用已有脱敏导出交付，同时将原始记录留在 DGX 供核对，提交前向助教确认允许的抽查方式。收到核查包后再确定缺失的原始材料及最终归档范围。
