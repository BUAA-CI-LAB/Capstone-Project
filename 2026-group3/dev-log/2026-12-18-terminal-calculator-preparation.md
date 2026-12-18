# Step16：虚拟终端和计算器准备

人员编写需求与固定验收，不提供product实现代码；网页仍由本地模型通过Harness增量生成。

## 修改

- tasks/D03-terminal-calculator.md：命令与路径语义、共享文件、touch已有文件保护、纯文本cat、
  计算器控件与数学输入、错误恢复、新窗口通用控件和本轮范围。
- harness/check_terminal_calculator.py：先完整回归旧模块，再进行真实终端/计算器UI交互，
  三应用共享文件、刷新/删除、四则/优先级/括号/小数/错误，以及新窗口生命周期与最小尺寸。
  fs只读核对；保留交互、命令返回、算例、几何、虚拟文件、截图和浏览器Trace。
- harness/stages.py：注册terminal-calculator阶段、任务、固定检查器及Trace目录。
- harness/source_policy.py：新阶段初始跳过稳定窗口/fs/files/notes实现，按需仍可读取；
  其他阶段的源码选择保持不变。
- harness/coding_tools.py、harness/run_d01.py：复用应用阶段的防重复读取与初始程序检查点。
- tests/test_terminal_calculator_stage.py：8项数值口径、目录列举匹配、阶段路由、源码选择、
  防循环及回归门禁和只读核对完整性测试。
- docs/interfaces.md、tasks/D03-apps.md、README.md：补充契约、拆分阶段和远程运行说明。
- dev-log/2026-12-18-files-notes-success.md：记录上一阶段终端回传结果及人工干预。

本地95项离线测试通过；尚未执行本轮真实浏览器验收、DGX生成或官方评测。
包不含product/.git/traces/模型/环境，服务器成品与原始记录保留。
