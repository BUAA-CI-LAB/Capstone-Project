# 开发日志：02 · AppWorld v0.2 复测验证与 3D 建筑领域 Harness 搭建

## 一、AppWorld v0.2 / v0.2_clean 复测对比（2026-12-08）

针对 `01` 中暴露的 `freezegun` 计时冻结与通用提交契约问题，在固定 5 题上依次完成 `v02` 与去除样例干扰后的纯净版 `v02_clean`（提交 `a0c56c3`）复测：

| 指标 | v0.1 基线 (`opt`) | v0.2 (`v02`) | v0.2 纯净契约 (`v02_clean`) |
| :--- | :--- | :--- | :--- |
| 任务成功率 (`TGC / SGC`) | `20.0%` (`1 / 5`) | `100.0%` (`5 / 5`) | `100.0%` (`5 / 5`) |
| 官方断言通过数 | `17 / 21` | `21 / 21` | `21 / 21` |
| 平均步数 / 题 | `20.0` | `19.6` | `20.4` |
| 每题平均 Token（输入 / 输出） | `139,782 / 1,722` | `109,961 / 1,651` | `118,455 / 1,748` |
| 前缀缓存命中率 (`vLLM /metrics`) | `86.15%` | `84.56%` | `84.98%` |
| 客户端 TTFT P50 / P95 | `0.0 / 0.0 ms`（冻结失真） | `1,473.5 / 2,106.1 ms` | `1,488.7 / 2,104.4 ms` |
| 客户端 TPOT P50 / P95 | `0.0 / 0.0 ms/tok` | `109.7 / 125.6 ms/tok` | `109.3 / 125.1 ms/tok` |
| 服务端平均 TTFT / TPOT | `606.7 ms` / `129.4 ms/tok` | `536.0 ms` / `129.0 ms/tok` | `538.9 ms` / `129.0 ms/tok` |
| 服务端输出吞吐（单并发） | `7.39 tokens/s` | `7.46 tokens/s` | `7.46 tokens/s` |

- 数据来源：`eval/results/appworld_group2_qwen38_27b_{opt,v02,v02_clean}.json`。
- 结论：去除提示词中类题干的领域示例与数字样例后（`a0c56c3`），5 题依旧保持 `100%` 通过（`21 / 21` 断言全过），同时 `real_monotonic()` 恢复了真实的客户端端到端延迟观测；平均输入 Token 较 v0.1 下降约 `15%`。

## 二、3D 建筑领域 Harness 与北京地标任务体系（2026-12-11）

参考 `reference_3d/Building New York City with Agents` 的 **L0–L4 自顶向下建筑分层思想**，完成面向主任务“北京三维地标群滚动漫游网站”的领域扩展（提交 `8a44b93`，共 23 个文件）：

1. **领域提示词与运行模式**：
   - 新增 `harness/prompts_3d.py`（`BUILDER_3D_SYSTEM_PROMPT`），定义 L0 城市场地 → L1 体量接地 → L2 立面结构韵律 → L3 雕塑性构件 → L4 程序化纹理与大气光照的工程规范；
   - `harness/cli.py` 与 `harness/loop.py` 新增 `--mode 3d`、`--max-output-tokens`（默认 `8192`）与 `--verify-timeout`（默认 `120s`）。
2. **Playwright Headless WebGL 几何 + 视觉探针**：
   - 重写 `harness/browser_tool.py` 并更新 `harness/tools.py` 的 `inspect_page` 工具：起本地静态服务加载 `product/`，按 `?p=` 滚轴进度与 `?view=` 视角切换，自动采集控制台/页面/HTTP 404 错误、`window.__sceneReady`、地标 `mesh_count` / `triangle_count` / 包围盒尺寸 / `ground_gap` / `in_frustum_ratio`、画面亮度均值与标准差、视角间像素差异、FPS 以及 PNG 截图。
3. **离线依赖与沙箱只读保护**：
   - 内置 `product/vendor/three.module.min.js` 与 `OrbitControls.js` 离线依赖，确保无外网 CDN 即可渲染；
   - `harness/sandbox.py` 禁止写入只读目录 `product/vendor/`，并在 `run_shell` 中将当前 Python 环境加入 `PATH`。
4. **北京地标规格与 M1～M5 分阶段验收脚本**：
   - 编写 `tasks/specs/beijing_landmarks.json`（坐标、尺寸、相机路径与昼/暮/夜大气预设）与 `tasks/guide_3d.md`；
   - 拆分为 5 个增量模块：`m1_foundation`（基础底座与几何/纹理工具）、`m2_forbidden_city`（故宫太和殿中轴）、`m3_cbd`（中国尊 + CCTV + 国贸）、`m4_olympic`（鸟巢 + 水立方 + 奥林匹克塔）、`m5_scroll_ui`（滚动叙事 UI 与交互打磨），并配套只读自动化验收脚本 `tasks/verify_common.py`、`tasks/verify_m1~m5.py` 及单测 `tests/test_3d_harness.py`。

## 三、Harness 迭代记录（v0.2 → v0.3）

| 日期 | 改动 | 动机 | 效果 | 提交 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-08 | `eval/appworld_adapter.py` 清理提示词中的领域与数值示例，仅保留通用 API 契约 | 消除过拟合评测题目的风险，保证结果可复现、合规 | `v02_clean` 复测 5 题 `100%` 通过（`21/21`），延迟指标完整 | `a0c56c3` |
| 2026-12-11 | 引入 3D 领域提示词、Playwright WebGL 几何/视觉探针、只读 vendor 保护与 M1～M5 规格验收 | 打通“代码编写 → 无头 3D 渲染诊断 → 指标验收”闭环 | `tests/test_3d_harness.py` 通过，具备自主构建北京 3D 地标的前置条件 | `8a44b93` |
