# Step21 AppWorld接入

在Odyssey最终5/5基础上新增AppWorld，官方版本固定0.1.3.post1。课程PDF第6、7页为统一评测要求，官方tag文档与源码核对了安装、数据目录、API文档查询、world.execute、task_completed、CLI evaluate、dataset列表与输出位置。AppWorld旧依赖使用Pydantic 1，另建CPU环境，继续连接8103本地服务。独立子进程避免官方应用环境冻结时间干扰Harness测量。没有获取测试数据、隐藏答案或评测条件用于开发。

- requirements-appworld.txt、config/appworld_tasks.json：版本、五个课程编号。
- evaluation/prepare_appworld.py：校验安装版本和官方数据编号，注册专用数据集。
- harness/appworld_worker.py：隔离进程内官方AppWorld，默认安全检查开启，load_ground_truth=False，额外限制宿主机访问与内部对象，按官方公开API名称执行模型代码。仅通过JSON交换任务输入、代码、执行结果和完成状态。附加限制不是OS级隔离。
- harness/appworld_agent.py：复用流式客户端、真实tokenize容量检查、两层Trace、持久Python会话；工具结果分页与完整本地保存，实际完成API判断、预算、截断与超时处理；两个profile仅改变工具观察分页字符数10000/3500。
- harness/eval_appworld.py：五道题全新实验、源码与任务统计，禁止重用实验标签；独立评分。
- harness/appworld_smoke.py：开发世界中的API读取探针和两次合成计算模型调用，核验有状态环境和工具协议。
- evaluation/export_appworld.py：只导出官方成功标志、运行/服务指标和事件元数据，原始受限资料与完整Trace留在DGX。
- harness/run_d01.py：Git源码记录时包括新依赖文件。
- tests/test_appworld.py：8项离线契约与执行循环测试。全部164项通过；真实AppWorld和本地模型仍待DGX验证。
- docs/APPWORLD_QUICKSTART.md、README.md：上传、安装、冒烟、两套实验、独立评测与回传说明。
