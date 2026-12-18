# Step15第一次运行与续修准备

来源：组员粘贴终端输出，完整Trace与应用源码未收到；不能据截断的错误确定具体实现缺陷。

## 原始结果

- run_id：20261218T072215722338Z-f9c31eca，task=D03-files-notes。
- status=budget_exhausted，acceptance_passed=false，未通过本轮验收，正式成品仍为此前版本。
- 最终checks已包含d01_d02_regression_passed、files_controls_present、ui_create_nested_directories_and_file。
- 最后报错为“UI保存必须更新共享fs”，实际读值在粘贴输出中截断；不能断言唯一原因是未绑定按钮。
- 模型两次改HTML、生成files.js并补脚本引用；尚无完整应用正确性的证据。
- 16次模型请求、16次token预检、22次工具调用，total_tokens=132238，耗时458.784235秒，4次验收。
- 工具细分：3次程序读取、2次程序检查点、17次模型工具。模型6次list_files重复列同一清单，
  共5次read_file分3轮读取app.js/fs.js；不能把这些读取全部当成无效，但重复列目录可避免。

## 本次改动与续修

- harness/coding_tools.py：仅files-notes阶段移除list_files声明，因为每轮状态已附完整当前文件名/哈希。
  不删除实际文件记录；保留read_file按需读取依赖，原阶段工具行为保持兼容。
- tasks/D03-files-notes.md：明确文件清单位置，避免消耗轮次重复列目录。
- tests/test_files_notes_stage.py：检查移除重复入口后文件哈希仍真实提供、依赖读取可用、旧阶段兼容。
- README.md：增加原工作区预检和精确续修命令。

本地84项离线测试通过；没有代替本地模型写任何product应用代码，也没有放宽验收。
不直接提高请求预算掩盖循环，保留默认16次请求，从含files.js的原工作区继续。
人员提示仅说明已通过部分和失败现象，要求核对记事本保存绑定、路径、写入参数与报错，
提示随repair-note记录，不把推测伪装成已验证根因。真实远程续修结果待采集。
