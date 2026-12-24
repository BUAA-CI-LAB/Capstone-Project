# 开发日志：03 · 北京 3D 地标 M1～M3 自主生成迭代与 VLM 视觉自检改造

## 一、M1～M3 自主生成阶段进展（2026-12-14）

基于 `8a44b93` 搭建的 3D Harness 与本地 `Qwen3.8-27B-FP8` 推理服务，先后跑通 M1～M3 三个模块的自主代码生成、无头 WebGL 验证与自动 Git 提交：

| 阶段 | Run ID | 生成产物与核心内容 | 提交 |
| :--- | :--- | :--- | :--- |
| M1 基础底座 | `m1-foundation-20261214T055548Z-52c300` | `product/index.html`、`css/style.css`、`js/main.js`、`js/geo_kit.js`（屋顶/幕墙/水立方/大理石/地面程序化纹理与曲面屋顶、须弥座、柱廊、幕墙塔楼、拱桥等构建函数）、`js/urban_base.js`（城市底盘与昼/暮/夜大气预设），共 5 文件 `+1235` 行 | `5e8e64c` |
| M2 故宫中轴线 | `m2-forbiddencity-20261214T061743Z-96d9eb` | `product/js/landmarks/forbidden_city.js`（庭院、宫墙、角楼、配殿、金水河、太和门、格子门窗、斗拱、御路石雕、太和殿及灯光，`+378` 行）并注册至 `window.__landmarks.forbidden_city` | `f71ca3b` |
| M3 国贸 CBD | `m3-cbd-20261214T070416Z-92843d` | `product/js/landmarks/cbd.js`（中国尊、CCTV 双倾斜悬挑塔楼、国贸中心与周边体量及动态更新回调，`+417` 行）并注册至 `window.__landmarks.cbd` | `ac87026` |

## 二、实战问题与 Harness 迭代记录（v0.3 → v0.4，已提交）

在连续跑通 M1～M3 的过程中，针对长上下文报错、只读死循环与 3D 接地排障痛点进行了 5 次定向修复与增强：

| 日期 | 改动 | 动机（对应的失败现象） | 效果 | 提交 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-14 | `loop.py` 引入 `model_max_len=32768` 按轮动态钳制 `turn_max_tokens`；`llm_client.py` 透出 HTTP 错误体前 500 字符；`prompts_3d.py` 约束模块精炼（160–280 行） | 固定 `max_output_tokens=8192` 在长上下文下易触发 `prompt + max_tokens > 32768` 的 HTTP 400 报错，且原报错缺少服务端详情 | 消除窗口溢出 400 报错，HTTP 失败可直接定位原因 | `40472f6` |
| 2026-12-14 | `tasks/guide_3d.md` 新增第 6 条：明确 `product/` 为自包含 Web 根目录，禁止前端 `fetch('tasks/...')` | 浏览器访问 `tasks/specs/...` 触发 HTTP 404，导致验收失败 | M1 生成改为在 `main.js` 内联配置，零 404 通过 | `df6040e` |
| 2026-12-14 | `context.py` 回调 `estimate_tokens` 为 `2.9` 字符/token；`loop.py` 调整 `context_max_tokens=23000`、`keep_recent_tools=10`，结合真实 `last_prompt_toks` 估算并新增 `read_file` 重复提醒 | 估算过保守导致频繁压缩历史、刚读完的文件被洗掉引发“读文件—压缩—失忆”循环，且破坏 vLLM KV Cache 前缀 | 显著减少无意义压缩与重读，保持高前缀缓存命中 | `f249a8f` |
| 2026-12-14 | `loop.py` 将重复调用拦截扩展至 `read_file`/`run_shell`/`list_dir`（`[Harness Guard]`），并新增连续 4 步未写代码即触发的 `[Harness Progress Gate]` | M2 运行初期 Agent 出现反复排查与读取而不落盘代码的“分析瘫痪”现象 | 强制推进代码生成与验证，顺利跑通 M2 与 M3 | `6de8072` |
| 2026-12-14 | `browser_tool.py` 在 `_IN_PAGE_PROBE_JS` 遍历子网格并上报 `lowest_part`（`name`、`min_y`、`center`） | 仅靠地标整体 `ground_gap` 难以定位复杂建筑群中是哪个子构件浮空或下沉 | Agent 可直接按构件名和坐标精准修复接地偏差 | `e726d98` |

## 三、架构演进：引入原生多模态 VLM 视觉自检闭环（进行中 / 工作区未提交）

仅依赖几何数值指标（mesh/三角面数、包围盒、`ground_gap`、亮度方差）仍无法识别屋顶翻转、模型穿插、遮挡、材质塑料感或构图缺陷。当前工作区正在推进 v0.5 视觉闭环升级（尚未提交）：

1. **新增多模态视觉评审器**（`harness/vlm_critic.py`）：实现 `VLMVisualCritic`，将 Playwright 渲染截图缩放编码为 base64 JPEG（`max_width=896`），结合几何遥测摘要调用本地 `Qwen3.8-27B` 多模态接口，返回结构化 JSON 评审（`passed`、`score`、`summary`、`defects`、`fixes`）。
2. **全链路接入与 Trace 观测**：
   - `harness/cli.py` 与 `harness/loop.py` 新增 `--vlm-review` 开关与 `RunConfig.enable_vlm_review`；
   - `harness/tools.py` 的 `inspect_page` 新增 `vlm_review` 与 `review_focus` 参数，自动回填 `vlm_review` 结果并在未通过时写入 `warnings`；
   - `harness/tracer.py` 新增 `log_vlm()` 记录 `type="vlm_review"` 事件、耗时与 Token 消耗；
   - `tests/test_3d_harness.py` 新增本地 mock VLM 单测 `test_vlm_visual_critic_sends_image_url_and_logs_trace`。
3. **探针超时与 3D 提示词升级**：
   - `harness/browser_tool.py` 将 `timeout_ms` 从 `15000` 提升至 `25000`、`wait_ready_ms` 从 `5000` 提升至 `12000`，适配更重场景；
   - `harness/prompts_3d.py` 升级为面向 `./vendor/arch_sdk.js`、PMREM 环境反射/Rayleigh 天空/ACES 色调映射以及“几何探针 + VLM 视觉评审”双闭环的提示词规范；
   - 已清空工作区中旧版 M1～M3 的 `product/` 生成文件，准备在新架构就绪后重新生成。

> **当前待办**：`prompts_3d.py` 已引用 `./vendor/arch_sdk.js`，但 `product/vendor/arch_sdk.js` 尚未落盘；需补齐 `arch_sdk.js` 并提交本轮 VLM 改造后，再基于 `--mode 3d --vlm-review` 重新跑通 M1～M5。
