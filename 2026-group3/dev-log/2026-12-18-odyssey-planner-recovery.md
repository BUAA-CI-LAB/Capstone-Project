# Step20：优化版复测与规划恢复

收到第一次优化版原始评测包。1/5→2/5，日历题通过，中位数题保持通过。两个批次的任务、输入、模型与预算检查一致。优化批次另三题在规划请求后立即报错：一题finish_reason=length且384输出token，两题finish_reason=stop但可见内容为空。原始SSE核对确认没有可见回复，服务器内部原因尚未确认。147份周期采样及10份前后快照均成功。完整诊断见outputs/odyssey-optimized-r1-review/优化轮次核对记录.md。

修改 harness/office_agent.py：优化模式遇到空或截断的规划返回时，明确记录planner_fallback与来源为harness_fallback的通用执行流程，再进入原工具循环；原请求仍计预算。记录planner阶段的truncated_generation和每题planner_fallbacks。基线规划失败仍按原失败路径。

修改 harness/eval_odyssey.py：批次汇总planner_fallbacks。修改 tests/test_office_optimized.py：两个回归测试分别模拟空stop和空length，检查真实读写继续、来源可追踪、调用预算和独立评分状态。156项本地测试通过。保持官方评测文件、任务与模型配置。采用同一优化profile、新源码版本和新目录r2，保存原r1结果，以便复现和报告。
