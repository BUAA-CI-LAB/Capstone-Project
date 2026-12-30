# D04完整诊断：设置入口挡住贴靠窗口控件，设置脚本缺失

## 材料核对

组员提供d04-desktop-settings-debug.tar.gz，31,508,316字节，SHA256：
bf00f9d6a1e017a31d0a2eb2a8f924452b1839310c6cc07ac136e6a85a2913e5。
完整gzip校验通过，检查成员路径/类型后解包427项，展开39,208,960字节。
独立审核目录为outputs/d04-review；原包不改动。来源写入历史、起始快照、当前工作区哈希
验证通过，固定D04检查器与本地源码一致。核对结果保存在verification-result.json。

## 明确根因

运行20261218T094935044622Z-c2d9e8f7最后check-008报告：files窗口已右贴靠，
window-minimize自身可见、可用且稳定，但settings-toggle持续intercepts pointer events。
theme.css把.settings-toggle-wrap放在top:12px/right:12px、z-index:10000，
它覆盖了右贴靠窗口的标题栏按钮。失败截图也显示“设置”按钮压在右上角窗口控件上。
不能通过force点击、放宽回归或单纯反复调整层级来忽略真实遮挡；应把设置入口放到
窗口可用区域之外的任务栏预留位置，同时修改容器定位，面板可在任务栏上方展开。

HTML末尾已引用settings.js，但当前工作区没有该文件。
因此面板开关、主题/背景切换及独立localStorage保存恢复仍需由本地模型实现。
已有theme.css包含两主题/两背景及圆点尺寸样式，dock.js同步实际窗口class和状态；
应保留这些成果与四应用，不重新开发或清空文件系统。

## 历史检查口径

check-002/003曾卡在dock状态未更新；补dock脚本引用后，check-004/005卡在空圆点没有可见尺寸，
当时theme.css尚未接入。接入CSS后，check-006/007/008稳定重现设置入口遮挡。
这些阶段性错误不能全部当作当前版本仍存在的同一缺陷。
本轮整体仍是budget_exhausted/acceptance_passed=false；没有成功发布。

## 下一步与修改范围

本次只更新诊断日志和README，不修改Harness、固定验收或product代码，不需要新上传包。
用现有context_smoke预检同一来源工作区，再通过run_task --resume-run续修。
人员repair-note将明确以上定位，由DGX本地模型实际修改HTML/CSS并补settings.js。
当前最新候选已验收失败，不重复finalize同一版本；修复后需要真实完整验收。
本地未运行修改后的浏览器验收，未预填修复成功或性能数据。
