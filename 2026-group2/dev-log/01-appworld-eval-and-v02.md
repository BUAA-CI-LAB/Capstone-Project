# 开发日志：01 · AppWorld 首轮实测与 Harness v0.2 迭代

## 一、首轮 AppWorld 评测基线数据（`group2_qwen38_27b_opt`）

- 推理服务：`Qwen3.8-27B-FP8`（`vLLM 0.31.0`，端口 `8102`，`--gpu-memory-utilization 0.38`，`--max-model-len 32768`，`--max-num-seqs 64`，`--enable-prefix-caching`）
- 峰值系统已用内存：`54 GiB`（较启动前净增约 `47.1 GiB`，剩余 `67 GiB` 可用）
- 运行范围：AppWorld 固定 5 题（总计 100 次模型请求，无并发抢占）

| 指标类别 | 指标 | 实测值 | 统计口径 |
| :--- | :--- | :--- | :--- |
| Agent 层 | 任务成功率 | `20.0%` (`1 / 5`) | `appworld.evaluate_tasks` 官方判定 |
| Agent 层 | 断言通过总数 | `17 / 21` | 业务数据库状态断言全对，4 题仅卡在 `answer` 格式 |
| Agent 层 | 平均步数 | `20.0` 步/题 | 单题上限 35 步 |
| Agent 层 | 每题平均 Token | `139,782.2` 输入 / `1,721.8` 输出 | API 返回累加 |
| 服务层 | 前缀缓存命中率 | `86.15%` (`602,112 / 698,911`) | `vLLM /metrics` 增量 |
| 服务层 | 服务端平均 TTFT / TPOT | `606.7 ms` / `129.4 ms/tok` | `vLLM /metrics` 增量 |
| 服务层 | 服务端输出吞吐（单并发） | `7.39 tokens/s` | `generation_tokens / e2e_latency_sum` |

## 二、问题与排查（源自首轮 Trace 分析）

| 日期 | 现象 | Trace 位置 | 排查结论 |
| :--- | :--- | :--- | :--- |
| 2026-12-08 | 客户端记录 `ttft_ms`、`duration_ms` 全为 `0.0`，时间戳停留在 `2023-05-18` | `traces/group2_qwen38_27b_opt_*/trace.jsonl` | AppWorld 内置 `freezegun` 冻结了 `time.perf_counter()` 与 `datetime.now()` |
| 2026-12-08 | 3 道纯操作题业务状态全对却被判失败；1 道计算题数值算对却比对失败 | `eval/results/appworld_group2_qwen38_27b_opt.json` | 操作题向 `complete_task(answer=...)` 多传了文字总结（官方要求 `null`）；计算题带了 `$` 符号 |
| 2026-12-08 | 5 题共出现 16 次 API 猜测报错，部分单步打印超 8,000 字符使上下文增至 21K | `traces/group2_qwen38_27b_opt_3aa1a22_1/` | 需在通用指令中强化“先查 `api_docs`、精简 `print`、禁止 `import apis`”，并收紧工具截断 |

## 五、Harness 迭代记录（v0.1 → v0.2）

| 日期 | 改动 | 动机（对应的失败案例） | 效果 |
| :--- | :--- | :--- | :--- |
| 2026-12-08 | `harness/tracer.py` 新增 `real_monotonic()` 与 `CLOCK_REALTIME` 版 `now_iso()`，全模块替换 `perf_counter` | 消除 `freezegun` 导致的客户端 `0.0ms` 计时失真与超时判断失效 | 单元测试验证 `perf_counter` 被冻结时仍可准确计时 |
| 2026-12-08 | `scrape_vllm_metrics()` 过滤 `_bucket`/`_created` 并新增 `summarize_vllm_metrics()` | 精简 `service_metrics.json`，直接输出服务端 TTFT/TPOT/吞吐均值 | `eval/run_appworld.py` 复用后自动给出完整服务端汇总 |
| 2026-12-08 | 优化 `APPWORLD_SYSTEM` 通用提交与查文档规范；默认 `max_tool_chars=4500`；识别 `Execution failed.` 标记 `exit_code=1` | 修复 4 题通用 `complete_task` 提交格式失配，减少大输出膨胀与猜测报错 | 已通过零 GPU 单元测试验证（待下一轮重跑 5 题实测） |
