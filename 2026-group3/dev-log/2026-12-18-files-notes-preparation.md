# Step15：文件管理器与记事本真实交互准备

只准备人员需求、固定验收与Harness接入，不编写product应用实现或调用DGX模型。

## 修改文件和原因

- tasks/D03-files-notes.md：把D03拆成可验收的小阶段，本轮先做files/notes两个应用，
  明确可见控件、双击打开、共享读写、另存路径、重复创建保护、错误状态与布局。
- docs/interfaces.md：记录两应用接口和新建/保存的不同覆盖语义。
- harness/check_files_notes.py：先完整回归D01+D02，再真实点击/输入创建、编辑、保存、
  重开、刷新、删除；共享fs只用于只读核对，不代替用户写入。保存操作日志、错误反馈、
  虚拟文件前后产物、截图和浏览器Trace；失败位置和原始错误保留。
- harness/stages.py：注册files-notes，Trace为traces/d03-files-notes，任务为D03-files-notes。
- harness/source_policy.py：新阶段默认读取集成HTML、样式与新应用文件，稳定窗口/文件系统
  库暂不预载；所有文件仍记录实际哈希，模型可read_file按需读取，不编造依赖摘要。
- harness/run_d01.py、harness/context_smoke.py：开发和预检使用一致的初始源码选择策略，
  新阶段先进行真实程序读取与验收；仍有每次生成前的实际token容量检查。
- tests/test_files_notes_stage.py：8项阶段路由、依赖可读性、交互日志、回归门禁和验收完整性测试。
- dev-log/2026-12-18-filesystem-success.md：按终端回传记录D02结果和人工干预。
- README.md：上传、预检和开发命令，明确终端/计算器未包含在本轮。

本地83项离线测试通过；没有在本地执行真实D03浏览器交互，也没有生成应用代码。
完整远程验证待组员运行。只读数据核对不能当作UI操作，最终成功仍需实际验收通过和Git提交。
提交包不含product、.git、traces、模型或环境，不覆盖服务器当前成品与历史。
