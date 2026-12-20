# Step24 开发记录

上一轮 guarded 在官方固定集通过 4/5。保留该批次与之前的所有原始结果。本次以通用的资源预算和截断处理为改进目标，未访问隐藏评分条件或编写特定题目解法。

- harness/appworld_adaptive.py 新增预算阶段、恢复提示与复核提交校验。harness/appworld_agent.py 仅在 adaptive 模式下启用这些流程。harness/stream_client.py 在该模式下丢弃显式截断的残缺工具调用，保留原始流。
- harness/eval_appworld.py、evaluation/run_guarded.py 和 evaluation/export_appworld.py 增加独立运行标签、阶段统计和脱敏导出字段。保留两步提交、旧模式默认值和官方评分机制。
- tests/test_appworld.py、tests/test_stream_client.py 增加离线模拟测试。README.md 和 docs/APPWORLD_ADAPTIVE.md 说明升级与复测流程。

本地验证覆盖启动阶段兼容、预算触发、证据不足、截断恢复、单次请求提交及官方环境未确认完成时的状态。开发集和正式集分开运行，实际结果以后续 DGX 记录为准。
