# Step22 AppWorld成功率优先配置

上一阶段分页优化维持2/5，降低耗时与token但未提升任务成功率。依据通用Harness已有结构增加独立accuracy配置，着重持久执行记忆和足够任务预算。没有读取固定测试题的隐藏条件、详细评分或私有数据库，不针对题号生成专用操作。

- 新增harness/appworld_memory.py：真实工具观察关键词检索、执行记录与模型工作笔记，代码事实包含实际观察编号/API名/赋值名及状态，全文记录独立保存。
- harness/appworld_agent.py：accuracy提供新增两个工具并附加通用执行提示；上下文裁剪保留持久记录的可索引视图。其它配置原逻辑保留。
- evaluation/prepare_appworld.py、harness/eval_appworld.py、evaluation/export_appworld.py：独立、与课程题不重叠的dev子集注册与评测导出，原固定五题继续使用原数据列表。
- tests/test_appworld.py：新增3项回归，全部167项测试通过。
- docs/APPWORLD_ACCURACY.md：配置、dev验证及后续固定配置评测命令。

建议新配置48次模型调用、72次工具、3600秒任务上限，较原预算增加。该实验比较成功率与额外成本，是组合能力改进而非原分页单变量优化。实际远程结果未知，原始结果和提交版本保留。
