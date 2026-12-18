# Step20 规划恢复复测

第一次优化结果2/5。三题收到空或截断规划后直接退出。修正后遇到这两种返回会记录恢复事件并继续执行。156项本地测试通过。

将 final-project-desktop-step20.zip 放到服务器家目录，在原终端B执行：

```bash
cd ~
unzip -o final-project-desktop-step20.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -q
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8103/v1/models
```

测试通过且模型服务可用后，使用全新目录运行五题。

```bash
python -m evaluation.prepare_odyssey --workspace runs/odyssey-optimized-r2/workspaces
mkdir -p traces/console
set -o pipefail
python -m harness.eval_odyssey \
  --profile optimized \
  --workspace runs/odyssey-optimized-r2/workspaces \
  --output runs/odyssey-optimized-r2/agent \
  --max-calls 24 --max-tools 48 --max-output-tokens 2048 \
  --request-timeout 600 --max-seconds 2400 \
  2>&1 | tee "traces/console/odyssey-optimized-r2-$(date -u +%Y%m%d-%H%M%S).log"
```

整批结束后运行独立判定和比较：

```bash
python vendor/odyssey-lite/judge.py \
  --workspace runs/odyssey-optimized-r2/workspaces \
  --output runs/odyssey-optimized-r2/official-results.json
python -m evaluation.compare_odyssey \
  --baseline runs/odyssey-baseline-r1 \
  --optimized runs/odyssey-optimized-r2 \
  --output runs/odyssey-comparison-r2.json
tar -czf odyssey-optimized-r2-materials.tar.gz \
  runs/odyssey-optimized-r2 runs/odyssey-comparison-r2.json
```

基线及优化r1材料已回传，r2只需打包新结果与对比JSON。恢复事件和调用计数留在新Trace。AppWorld仍需完成。
