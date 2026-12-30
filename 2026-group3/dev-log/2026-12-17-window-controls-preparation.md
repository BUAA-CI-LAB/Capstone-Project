# 双窗口收尾已完成，准备窗口控制阶段

## 实际收到的收尾记录

- 原生成运行：20261217T103608955118Z-7641d646，原状态budget_exhausted，保持不变。
- 收尾运行：20261217T112919131017Z-3751f919。
- task=D01-two-windows-finalize，status=passed、acceptance_passed=true、published=true。
- product_commit=9eed5d9377aaac98cfc4573a4dddcb251fc6cca2。
- llm_calls=0，total_tokens=0，tool_calls=1，check_runs=1，耗时2.4226秒。

这是组员回传的终端结果，表明双窗口重新验收并发布成功；尚未收到此次完整Trace做本地逐文件复核。
不能把原生成运行与补验发布拼接成一次全自动成功，也不能拿2.42秒当模型开发性能。

## 第三阶段准备修改

- tasks/D01-window-controls.md：两窗缩放、最小尺寸、最小化、恢复入口、启动按钮恢复、
  保留位置尺寸和统一管理接口。保留旧功能，不加入贴靠、文件系统和文本编辑。
- harness/check_window_controls.py：先调用原双窗口固定回归，再在新浏览器上下文操作缩放手柄、
  最小化/恢复按钮和应用启动按钮。检查窗口本身真实大小变化、另一个窗口不受影响、
  恢复几何状态、实际置顶和恢复后拖动；保存新截图、browser-trace、层级/几何结果和错误。
- harness/run_d01.py、coding_tools.py：增加window-controls阶段及固定验收白名单路由，
  保留自动检查点、上下文保护和事实摘要；提示每轮最多读两个文件，长文件分页续读。
- harness/finalize_d01.py：事后收尾可选window-controls，来源目录、任务及manifest阶段均需匹配；
  旧双窗口默认命令保持兼容，来源/哈希/旧正式成品保护仍有效。
- tests/test_window_controls.py、test_finalize_d01.py：检查几何状态断言、回归失败阻止本阶段通过、
  固定验收路由和来源阶段匹配。
- README、docs/interfaces.md、tasks/D01-windows.md：更新阶段说明及运行命令。

本地39项离线测试全部通过。本地没有Python Playwright，尚未实际执行新网页浏览器验收；
测试中的模拟进程结果不算真实网页功能成功。远程应基于已提交的双窗口product只运行一次本阶段。
准备包不含product、.git、Trace、日志或模型权重；本轮没有编写主任务HTML/CSS/JS。
新增功能由本组Harness调用DGX本地模型生成，原始调用与检查必须保留。

后续顺序：本阶段通过后再加左右贴靠，完成完整D01；再推进共享文件系统及应用层功能。
