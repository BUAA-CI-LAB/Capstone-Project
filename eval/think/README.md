# Cobza 原生 BF16 27B 统一评测

在本组 DGX Spark 目录结构下运行。使用 Python 3.12、AppWorld 0.1.3.post1、vLLM 0.32.0、Qwen3.8-27B。推理和模拟器仅监听本机 8000、8188。用独立的新编号运行，先确认常驻模型在线和模拟器端口空闲。

- 默认模型目录为 ~/CobzaAgent/models/Qwen/Qwen3.8-27B，vLLM 位于同项目 .venv，可设置 COBZA。
- ROOT_AW 默认为 ../official-20261211，包含 appworld-venv 和 appworld-official-data。用官方方式安装并下载，APPWORLD_ROOT 可单独指定数据目录。不要发布解密数据。
- LITE 默认指向 ../odyssey-1220/pkg/odyssey-lite。Office 依赖见 judge-requirements.txt，默认从 ../odyssey-1220/env/lib/python3.12/site-packages 加载。
- 本轮为 think01-bf16。入口 run.sh 只负责评测，复用同级 watch27b/ 目录下由 watch.py 启动的常驻服务。将本包的 full.yaml 与 serving/watch.py 放在 ../watch27b/。如果已就绪，不要重复启动。服务原始日志、状态文件与 full.yaml 必须在该目录中，benchmark.py 会校验实际服务模型、精度和配置。
- 如果尚无服务，在 ../watch27b 下运行 tmux new-session -d -s cobza-watch27 'exec python3 -Bu watch.py' 并等待 status.json 显示 READY。该进程持续监控和重启模型，关闭评测不会停止它。模型服务为原生 BF16，32K 上下文，单并发，KV 缓存 5 GiB，启用前缀缓存和 eager 模式。服务只监听回环地址。

```bash
chmod +x run.sh
export PYTHONPATH="$PWD:$PWD/harness:$PWD/../odyssey-1220/env/lib/python3.12/site-packages"
../official-20261211/appworld-venv/bin/python -B -m unittest discover -s tools -v
bash smoke.sh && echo 0 >smoke.exit
bash batch.sh freshcheck
../official-20261211/appworld-venv/bin/python tools/verify.py freshcheck bf16
python3 tools/replay.py freshcheck bf16
python3 tools/metrics.py freshcheck bf16
```

benchmark.py 隔离评测准备、模型交互与事后评分。office.py 对历史按词面重合、文件名和一般偏好措辞检索，补邻句后按原顺序截断。列举全部 testbed 文件并按文件数平分只读预览额度，合计约 3000 字符，不做按题聚合。agent.py 使用 API 描述、方法名和任务词面重合选取至多十条参考签名，模型可选择完整方法名，也可检索目录后通过 api 工具调用其他公开业务方法。JSON Schema 根据注册工具与动态候选限制名称。bridge.py 仅负责接口参数、认证、分页和模拟器执行。loop.py 每轮接受一个 JSON 动作，compute 支持多条受限语句。actions.py 不直接执行任意模型脚本。每题至多 28 轮，每题最多 6 小时，输入预算 24000 token，思考和输出共享 32768 减实际输入 token 的剩余预算。使用 xhigh，温度 0，种子 1234，连续异常 4 次或连续 3 次重复触发停止。服务配置详见 settings.py。

原始记录位于 private/<编号>/<编号>-bf16/，包括分题双层 Trace、SSE、工作目录、服务日志和内存采样。tools/replay.py 依赖这些私有文件，离线读取模型原始响应，使用原先工具返回值，核对工具、轮次、参数与提交来源。工具回放不能验证模型计算正确性，官方判分由 tools/verify.py 复核。对外仅提供汇总、哈希和源码。勿把 private 或 AppWorld 实验目录上传。

