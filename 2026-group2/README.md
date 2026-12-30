# 京华漫游 · 第 2 组期末大作业

**[在线漫游北京 ↗](https://nxjiang-jnx.github.io/Capstone-Project-Final/)**　[故宫](https://nxjiang-jnx.github.io/Capstone-Project-Final/?p=0.25) · [国贸](https://nxjiang-jnx.github.io/Capstone-Project-Final/?p=0.55) · [奥林匹克公园](https://nxjiang-jnx.github.io/Capstone-Project-Final/?p=0.82) · [国贸夜景](https://nxjiang-jnx.github.io/Capstone-Project-Final/?p=1) · **[演示视频 (MP4)](./demo.mp4)**

使用支持 WebGL 2 的桌面版 Chrome 或 Edge。离线演示时，打开仓库中的 [index.html](./index.html)，点击 GitHub 文件右上角的「Download raw file」，双击下载的网页即可。场景资源、Three.js 和许可都已内嵌。

建议第一次观看时点击右下角的「自动漫游」，再点「沉浸」。约 80 秒的镜头从故宫中轴线出发，经国贸到达奥林匹克公园，最后回到国贸夜景。故宫、国贸和奥林匹克公园使用独立的场景与周边环境，跨区时画面叠化切换。建筑采用参数化造型，各区根据镜头调整比例和距离。

## 桌面操作

| 想做什么 | 操作 |
| --- | --- |
| 浏览和跳转 | 滚动鼠标滚轮前进或倒退，点击顶部章节直达地标。悬停在金色标记上查看名称。 |
| 改变光照 | 选择「晴空」「暮色」「夜景」，点击「随行」恢复自动切换。 |
| 自由环视 | 点击右上角的「自由环视」，拖动旋转视角，滚轮缩放。再次点击退出。 |
| 自由探索 | 点击右下角的「自由探索」或直接按 W、A、S、D。W/S 前后移动，A/D 左右平移，Q 下降，E 上升，按住 Shift 加速。 |
| 调整方向 | 在自由探索中按住鼠标右键拖动，或使用方向键。也可以按住右侧面板的移动键和方向键。 |
| 找回镜头 | R 在探索中复位。Esc 退出探索，返回进入时的漫游进度。沉浸观看时按 Esc 恢复界面。 |

在地址栏的 `index.html` 后追加 `?p=0.25` 可直接定位太和殿。进度取值为 0 到 1，`?p=0.55` 为国贸，`?p=0.82` 为奥林匹克公园，`?p=1` 为国贸夜景。

## 网页源码与离线打包

在仓库根目录运行 `python -m http.server 18745 --bind 127.0.0.1 --directory product`，然后打开 [本地预览](http://127.0.0.1:18745/)。模块化源码使用浏览器的 ES 模块和本地 Three.js r170，直接双击源码目录下的文件可能触发浏览器跨域限制。

在单台 DGX Spark 上，本组用 Qwen3.8-27B（FP8）先实现七类可复用构件，再通过同一套接口组装地标。故宫的太和殿和角楼都调用 `roof(w, d, h)`，通过面宽、进深和高度改变比例。国贸的塔楼与玻璃幕墙、鸟巢的钢梁和水立方的膜结构各有独立构件。

[`product/vendor/arch_sdk.js`](./product/vendor/arch_sdk.js) 是建筑组件入口。[`product/js/geo_kit.js`](./product/js/geo_kit.js) 转发这些组件，并提供纹理、随机数和批量实例化工具。建筑与场景均在 `product/` 内实现，网页运行时不访问模型服务。

如需从源码重新生成单文件网页，在 Python 3.10 或更新版本及 esbuild 0.25.12 环境下运行下列命令。esbuild 未加入 PATH 时，可加 `--esbuild` 指定可执行文件。

```bash
python scripts/pack_site.py
python scripts/pack_site.py --check-index index.html
```

双击 `.delivery/Beijing/index.html` 即可离线浏览。`.delivery/Beijing/Beijing-3D.zip` 只包含此网页，已内嵌脚本、样式和 Three.js 许可。开发机安装 Python 版 Playwright、Pillow 和 Chrome 后可检查真实的 SDK 调用及离线交互。

```bash
python scripts/check_sdk.py --channel chrome
python scripts/check_release.py --channel chrome --flight
```

## 仓库导航

| 目录 | 用途 |
| --- | --- |
| [product/](./product/) | 网页源码、本地 Three.js 及七类建筑构件。模型只能在该目录的授权范围内写入。 |
| [tasks/](./tasks/) | 任务说明、构件展台、只读验收脚本和[最终镜头参数](./tasks/specs/director.json)。 |
| [scripts/](./scripts/) | 启动任务、回放 Trace、检查 SDK 调用、打包与离线交互验证。 |
| [harness/](./harness/) | 编程智能体主循环、工具沙箱、上下文管理、浏览器自检和自动提交。 |
| [serving/](./serving/) | DGX Spark 本地 vLLM 服务。对照组与优化组仅切换自动前缀缓存。 |
| [eval/](./eval/) | OdysseyBench、AppWorld 适配器、本地关键词检索及[正式十题官方判定结果](./eval/results/)。 |
| [tests/](./tests/) | Harness 与评测适配器的回归测试，涵盖工具权限、浏览器检查、续跑和 Trace。 |
| [traces/](./traces/) | Spark 上的运行记录目录，原始请求和服务指标单独保存。 |
| [dev-log/](./dev-log/) | [京华漫游开发日志](./dev-log/05-京华漫游-开发日志.md)和前期记录。 |
| [demo.mp4](./demo.mp4) | 124 秒预录演示视频（含主任务 M0c 编码自检与三维网页漫游，以及两套统一评测官方判定与双层 Trace 回放）。 |
| [licenses/](./licenses/) | 随网页分发的 Three.js 许可。 |

## 在 DGX Spark 上开发

1. 在 tmux 中检查统一内存与第 2 组端口 `8102` 的占用，按可用资源配置 `GPU_MEM_UTIL`。服务命令二选一。
   ```bash
   tmux new -s vllm-g2
   ./serving/start_baseline.sh      # Baseline（关闭前缀缓存）
   # 或 ./serving/start_optimized.sh  # 优化后（开启前缀缓存）
   ```
2. 各阶段由 `scripts/module.sh` 对应到 `tasks/` 下的任务和验收命令。脚本调用本组 Harness，在独立 Git 工作树中运行 Qwen。验收通过后才提交产物并合并。运行记录保存在 Spark 的 `traces/`，原始记录与模型权重均不随网页分发。
3. 如需从组员本机访问模型，可建立 SSH 隧道。
   ```bash
   ssh -N -L 8000:127.0.0.1:8102 spark
   ```
   将 `spark` 换成自己的 SSH 主机别名。隧道建立后，将客户端的 `--base-url` 设为 `http://127.0.0.1:8000/v1`。

## 在 Linux 上运行回归测试

测试使用本地模拟服务和软件渲染，无需启动 vLLM 或加载权重。在安装了 Git、Node.js 和常用命令行工具的 Linux 环境中，使用 Python 3.12 和 Playwright Chromium。首次准备独立测试环境时运行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install playwright Pillow
python -m playwright install chromium
```

已有 Harness 虚拟环境时直接激活即可。如果 Chromium 安装在自定义缓存目录，请把 `PLAYWRIGHT_BROWSERS_PATH` 设为安装时使用的路径。从仓库根目录运行以下检查。

```bash
for f in serving/*.sh scripts/module.sh; do bash -n "$f" || exit 1; done
python -B -m unittest discover -s tests -v
```

## 统一评测与证据回放

[正式十题评测](./dev-log/08-正式十题评测.md)通过 9/10，平均 12.1 步。运行编号 `final-20261221T161710Z`。在保有原始数据的 Spark 仓库中，`python3 -B scripts/audit_final.py .delivery/final-20261221T161710Z` 可只读复核两个官方结果、请求关联、服务计数和内存样本。原始工作区、AppWorld 测试数据和对话不放入公开仓库。

在 Spark 仓库根目录使用 Bash 和 Python 3.12。Odyssey 需要 Linux Landlock ABI ≥ 3、libseccomp.so.2 和课程 odyssey-lite 包。现有环境为下方的 `$O/venv`，另建环境时安装 `eval/requirements-lite.txt`。AppWorld 使用独立环境和 appworld==0.1.3.post1，首次安装后在本地私有数据目录按课程说明执行 `appworld install` 和 `appworld download data`。本机已准备好 appworld_data，无需重复下载。禁止将该目录或工作区原件放入公开仓库。

**正式运行**　先确认组内短测已经结束、8102 端口空闲。下列命令在同一个 Bash 会话分段执行。每批使用新目录，两个评测串行使用同一服务。先确认启动日志和模型名，再进入下一段。

```bash
set -eo pipefail
umask 077
O="$HOME/workspace/dxz-workspace/odyssey_lite_20261218"
KIT="$O/official"
PY="$O/venv/bin/python"
AW="$HOME/venvs/appworld/bin/python"
mkdir -p .delivery
R=$(mktemp -d "$PWD/.delivery/final-XXXXXXXX")
B="group2_${R##*/}"
mkdir "$R/service"
echo "$B" > "$R/experiment"
git rev-parse HEAD > "$R/revision"
sha256sum harness/*.py eval/*.py serving/start_optimized.sh > "$R/inputs.sha256"
"$PY" -B "$KIT/prepare.py" --workspace "$R/workspace" > "$R/prepare.log"
GPU_MEM_UTIL=0.32 MAX_NUM_SEQS=4 MAX_MODEL_LEN=32768 PORT=8102 \
  bash -x serving/start_optimized.sh > "$R/service/server.log" 2>&1 &
export HARNESS_SERVER_PID=$!
trap 'if jobs -pr | grep -Fxq "$HARNESS_SERVER_PID"; then kill -TERM "$HARNESS_SERVER_PID"; fi' EXIT
echo "$HARNESS_SERVER_PID" > "$R/service/pid"
echo "$R"
```

待服务就绪，在同一终端执行以下命令。执行完毕或中途退出时只关闭本次启动的服务。判定脚本在五题模型调用结束后执行，不向模型传入判定条件。

```bash
kill -0 "$HARNESS_SERVER_PID"
ss -Hltnp 'sport = :8102' | grep -F "pid=$HARNESS_SERVER_PID,"
export NO_PROXY=127.0.0.1,localhost
curl -fsS http://127.0.0.1:8102/v1/models | tee "$R/service/models.json"
curl -fsS http://127.0.0.1:8102/metrics > "$R/service/initial.prom"
"$PY" -B eval/run_odyssey_lite.py --run-dir "$R" > "$R/run.log" 2>&1
curl -fsS http://127.0.0.1:8102/metrics > "$R/service/final.prom"
"$PY" -B "$KIT/judge.py" --workspace "$R/workspace" --output "$R/results.json" > "$R/judge.log" 2>&1
"$PY" -B eval/check_lite.py "$R" > "$R/audit.json"
curl -fsS http://127.0.0.1:8102/metrics > "$R/service/appworld_initial.prom"
"$AW" -B eval/run_appworld.py --experiment-name "$B" --max-steps 35 --max-tokens 3072 \
  --appworld-root "$PWD/appworld_data" > "$R/appworld.log" 2>&1
curl -fsS http://127.0.0.1:8102/metrics > "$R/service/appworld_final.prom"
cp "eval/results/appworld_$B.json" "$R/appworld.json"
kill -TERM "$HARNESS_SERVER_PID"
trap - EXIT
python3 -B scripts/audit_final.py "$R" --csv "$R/ten.csv" > "$R/ten.json"
```

Odyssey 的逐题记录、判定和双层日志在 `$R/cases.jsonl`、`$R/results.json`、`$R/traces/`。AppWorld 入口自动调用 evaluate_tasks，核对 `eval/results/appworld_$B.json` 的 official_evaluate_tasks 与本地 `appworld_data/experiments/outputs/$B/tasks/<题号>/evaluation/report.md`。逐题日志在 `traces/${B}_<题号>/`。统计十题时合并原始请求后计算分位数，命中率用累计命中量除以累计查询量，避免重复累计整轮和逐题窗口。

**无需 GPU 的复核**　在有组内原始证据的机器上运行下列命令。第一行重放 M0C 的文件写入并与 Git 比对。按返回的请求 ID 搜索同目录 trace.jsonl 和 service.jsonl，用步号查工具事件，再查 service_metrics.json 及 memory.jsonl。其余命令校验历史判定配套的请求与产物、算子数据和压缩包。

```bash
python3 -B scripts/audit_trace.py m0c-glass-20261215T133918Z-304977
python3 -B eval/check_lite.py ../dxz-workspace/odyssey_lite_20261218/pilot
(cd ../dxz-workspace/throughput_20261218 && sha256sum -c SHA256SUMS.txt && python3 -B verify.py)
```

算子复现实验在上述 throughput_20261218 目录另选空闲时段进行。运行 `bash start_gb10.sh rerun experiment`，使用全新目录名替代已存在的 rerun。按该目录 README 第 39 行起的流程启动 memory_watch.py，依次运行 measure.sh、diagnose.sh、run_more.sh。ab.py 在请求结束后交替切换 stock_prefill，六轮结果见新目录 ab.json。原始数据与口径见[开发日志第三节](./dev-log/05-京华漫游-开发日志.md#三优化实验记录)。该实验与正式十题分别统计。

## 提交与分发

GitHub Pages 从 [gh-pages 分支](https://github.com/nxjiang-jnx/Capstone-Project-Final/tree/gh-pages)的根目录发布。该分支仅包含与主分支一致的 `index.html` 和 `.nojekyll`。更新网站时，先在主分支校验离线成品，再将新网页提交到发布分支。

源码仓库保留完整 Git 提交历史、测试、验收脚本、开发日志与脱敏后的统一评测判定结果，按课程要求以独立分支 `2026-group2` 合入课题组课程仓库（`https://github.com/BUAA-CI-LAB/Capstone-Project`），以便对照核验 Harness 自动提交与双层 Trace。分享当前提交的干净源码快照时，也可执行 `git archive --format=zip --output=../Beijing-source.zip HEAD`。

模型权重、虚拟环境、AppWorld 解密数据、原始 Trace 和构建缓存均不随代码仓库上传。开发日志、小组报告、个人报告、双层 Trace 与评测原始记录、答辩 PPT 及 Demo 视频统一打包提交至 SPOC 平台。
