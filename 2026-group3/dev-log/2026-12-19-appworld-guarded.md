# 2026-12-19 AppWorld 通用防重复与提交复核

上次准确率版正式集通过 3/5，用时 3419.14 秒。脱敏统计中出现连续等长模型输出和完成状态与评分不一致的现象，无法由长度判断具体动作。保留基线、效率版、准确率版和原始结果。新增 guarded 实验，冻结上一轮调用与时间预算，用开发集检验通用方案。

修改涉及 harness/appworld_guard.py、harness/appworld_agent.py 和 harness/eval_appworld.py。增加短周期检测、动作暂缓、自动执行索引及提交复核。evaluation/prepare_appworld.py 增加跨场景开发集，evaluation/export_appworld.py 导出安全计数。evaluation/run_guarded.py 在模型运行结束后调用独立评分器，再封装脱敏导出目录。测试和操作记录见 tests/test_appworld.py、README.md 和 docs/APPWORLD_GUARDED.md。

本地通过 177 项离线测试。新增 10 项覆盖重复重放、长输出差异、交替循环恢复、提前提交、无效证据、复核状态、历史变量、场景去重、原配置兼容与模拟批处理。真实 DGX 开发集、正式集及开销待测。未改动网页成品、模型服务参数、官方评分器或固定五题。
