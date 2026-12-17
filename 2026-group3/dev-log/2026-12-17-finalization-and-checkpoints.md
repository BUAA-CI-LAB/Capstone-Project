# 双窗口补验通过、收尾发布与程序验收检查点

## 收到的实际结果

原始开发运行20261217T103608955118Z-7641d646：16次模型调用，17次工具，
56380总token，415.9415秒；生成HTML、windows.js、app.js和CSS，随后反复读取，
check_runs=0，status=budget_exhausted。不能表述成浏览器验收失败或自动端到端成功。

组员随后在同一工作区运行harness.check_two_windows，回传passed=true：

- 两个单例窗口打开。
- files前景z=14、notes背景z=12；点击notes后z=15高于files的14；
  再点files后z=16高于notes的15；三次overlap_hit_front均为true。
- files从(360,240)拖到(300,280)，notes从(150,120)拖到(270,190)，窗口尺寸均480×300。
- 关闭files时notes仍可见，两窗均可重开；统一管理API存在；page_errors及console_errors为空。

这是用户提供的固定检查输出，当前尚未收到该工作区和截图的完整归档，不能冒称本地逐文件复核。
当前可以确认“产物事后固定验收通过”，原Agent的自主验收流程仍失败。

## 本次准备

- 新增harness/finalize_d01.py：只针对已有双窗口运行，验证来源编号/阶段及起始哈希，
  重放成功写入事件的内容SHA256，与来源工作区逐文件核对；非记录修改则停止。
  新建独立Trace与冻结工作区，重新运行固定双窗口检查，不重新生成代码。
  正式product只能是该运行的起始版本或同一成品，防止覆盖后续开发；Git脏工作区也会阻止发布。
  发布前备份旧product，核对发布后哈希，提交使用原来的本地自动化身份。
  若Git提交失败，记录passed_uncommitted并保留已发布产物和备份。
  原运行及其budget_exhausted状态不改写；新summary为assisted-finalization，模型调用0次。
- 修改harness/run_d01.py：成功写入后两轮仍不验收，执行程序验收检查点；
  模型调用预算结束前若仍有待验收写入，也尝试一次固定验收。
  所有检查受剩余时间及工具预算约束，失败回填真实结果，标准不变。
- 修改harness/coding_tools.py：事件明确origin=model或harness；新summary分别记录
  harness_checkpoints、model_tool_calls及合计tool_calls。程序主动观察不伪装成模型工具调用。
- 新增tests/test_finalize_d01.py：验证原失败记录保留、旧成品备份、真实检查退出条件、
  未记录修改拒绝、后续正式产物保护、来源路径约束及模型预算结束时的检查点与计数。
- README：本轮更新与收尾命令。没有编写或修改主任务HTML/CSS/JS。

## 检验与边界

本地34项离线测试通过，包含实际文件复制/哈希校验及受控模拟的浏览器子进程。
本地仍无Python Playwright，不把模拟测试视为真实双窗口验收；DGX收尾执行结果待回传。
收尾成功后双窗口成为正式product，接下来再准备缩放、最小化/恢复和左右贴靠。
当前双窗口通过不代表完整D01或期末项目完成。
