# 定位最小化事件未绑定，准备从已有工作区续修

## 材料状态与可核实范围

收到d01-window-controls-repair.tar.gz，本地文件14680064字节。
整包读取发生EOF/Unexpected end of data，不能称完整归档校验通过。
顺序读取恢复143个完整成员，部分核查副本位于outputs/d01-window-controls-repair-review-20261217，
archive-status.json记录截断。恢复了五个工作区源码、完整events、summary、起始哈希、
多次失败result及部分原始请求；manifest位于缺失尾部，本地没有补造。
诊断依赖已完整读出的关键成员。服务器原Trace需保留；最终归档应重新完整打包。

## 真实失败与定位

来源运行20261217T131747581730Z-3266f5ab，16次生成请求、18次工具、8次验收，
79670总token，16次分词预检，892.4980秒。最终budget_exhausted，未发布。
第一次检查缺少可操作缩放手柄，随后模型修改CSS，后续检查通过缩放及最小320×200。
check-002至check-008的失败都在check_window_controls.py第84行：点击notes最小化后窗口仍可见，
定位器明确是app-window[data-app-id="notes"]，不是恢复按钮。
原双窗口回归通过；恢复流程尚未执行到，不能宣称其功能已验证。

源码证据：index.html有window-minimize和window-restore按钮，无内联处理；
windows.js有minimize/restore，CSS也有.app-window.minimized { display:none }；
app.js仍是旧86行版本，只绑定启动、关闭、聚焦和拖动，缺少最小化及恢复点击事件。
resize.js只处理缩放。因而现有按钮未接入相应管理函数，点击不改变窗口状态，与实际错误一致。
app.js的标题栏拖动只排除了关闭按钮，续修也应由本地模型检查其他按钮是否会误触拖动。

llm-016.request.json确实包含完整当前源码和具体错误，不能再把本次归因于早期源码缓存丢失。
失败后仍同时开放write_file/run_check，让模型反复选择重测，缺乏“修改后再验收”的执行约束。

## 准备代码修改（没有改主任务源码）

- harness/coding_tools.py：同版本失败时移除run_check，直接执行入口也拒绝模型批量重复检查；
  字节相同的重写不算版本变化；增加失败步骤和堆栈尾部供模型定位。
- harness/check_window_controls.py：只增加current_step诊断标签，不改变操作、阈值或通过条件。
- harness/run_d01.py：新增--resume-run和--repair-note；从原工作区创建新独立工作区，
  验证来源原始内容/哈希与正式成品基线，保存来源记录及两类起始哈希。
  将人员故障提示明确记录为提示，不冒称模型发现或已经修复。
  程序真实读取继承源码并计harness_read_calls，重新固定验收，再让本地模型修复。
  修复后验收通过才发布；原运行budget_exhausted不改写。
- harness/finalize_d01.py：验证续修来源链和工作区起始版本，拒绝循环来源；
  旧双窗口收尾仍兼容，继承文件不冒充本轮生成。
- tests/test_d01_progress.py、test_finalize_d01.py：覆盖同版失败不得重验、真正修改才开放、
  续修继承和检查、动态工具选择、模型修改后重新验收、工具来源计数及旧记录保留。
- README及本日志：更新说明及续修命令。

50项离线测试全部通过。测试中模拟了浏览器子进程，不代表本次新增功能真实通过。
未调用DGX模型，未直接修复HTML/CSS/JS；修复工作仍由本组Harness调用本地模型完成。
下一次结果需区分继承已有产物、人员提示、程序检查与模型新增修改，不能说整个产物从头自主生成。
