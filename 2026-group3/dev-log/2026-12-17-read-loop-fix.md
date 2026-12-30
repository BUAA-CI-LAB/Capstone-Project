# 双窗口重复读取：上下文裁剪缺陷修复

材料：组员回传终端文本roup3@spark-b1a6~final-project-desk.txt。
目标运行：20261217T101210158395Z-d20ce9f5。
终端记录12次模型请求、30次工具调用，183.1565秒，total_tokens=21033，
status=budget_exhausted，stop_reason=tool_call_budget_exhausted，check_runs=0。
可见工具均为重复读取index.html、app.js、styles.css；没有write_file或run_check。
这不是600秒等待超时，也不能增加工具次数来当作修复。未验收或发布新产物。

## 本地复现

用上次回传的真实product三个文件、当前双窗口任务、同一轮三个read_file调用构造上下文。
原来的10000字节预算会把整个最新工具轮丢掉：kept_rounds=0、omitted_rounds=1，
最终请求只剩约5492字节的系统/任务/状态，三个源码观察均不在模型上下文里。
这是可复现的Harness缺陷，与终端所见的重复读取相符。
本次尚未收到失败运行的完整Trace，不能宣称已经逐条核对远程context事件或模型内在原因。

## 修复

- harness/run_d01.py：近似输入字节预算改为14000；裁剪旧历史时必须保留最近一轮真实工具观察，
  以及之后附加的提示。若最近完整观察仍超限，明确报latest_round_context_overflow并保留Trace，
  不再悄悄丢掉刚读到的内容。每次记录limit_bytes和latest_round_preserved。
- 连续两轮在相同文件版本上读取相同范围时追加警告；连续第三轮明确报repeated_read_without_progress，
  停止并保留记录。实际文件内容或读取范围变化会重置检测；未把重复调用隐藏或伪装成成功。
- harness/coding_tools.py：read_file返回returned_lines及next_start_line；按完整行限制4000字符，
  避免截断一行后误报分页位置。单行本身超长时明确报错，要求产物拆为可读短行。
  文件状态保留当前版本最近4个读取范围，修改版本后旧范围不再视为已读。
- tests/test_d01_progress.py：覆盖保留三个读取结果、警告不挤掉实际观察、明确拒绝过长最新观察、
  重复检测及版本重置、95行文件续读与读取记录版本失效。
- README：补充更新及重跑命令。主任务、浏览器验收标准、服务配置未变，未编写主任务产物。

## 检验

27项离线测试全部通过。同一回传product的本地复现中，修复后kept_rounds=1、
omitted_rounds=0、utf8_bytes=10715，三个工具观察均保留。
该检验是上下文构造回归，不是模型调用或网页功能成功；DGX复测待采集。
14000字节是近似输入限制，不等于token精确测量；服务若报上下文长度错误仍按错误处理。

保留本次失败Trace及上次通过的product。step07包不含产物、.git、Trace或服务日志。
覆盖更新后在原group3-development会话运行同一two-windows命令一次，不提高工具预算，
不需要为此次客户端修复重启健康的模型服务。
