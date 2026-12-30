# 用完整window-controls Trace诊断源码记忆丢失并修复

来源：d01-window-controls-debug.tar.gz，64个文件。
原件保留，安全展开的只读核查副本及重放结果位于outputs/d01-window-controls-review-20261217。
本次未修改正式product，未写主任务源码。

## 已核对的事实

运行20261217T113842471855Z-8845fdb6：16次模型生成请求、30次read_file、
51176总token、408.4706秒、check_runs=0，budget_exhausted。
模型未输出修改或验收，工作区与起始成品相同；不是本轮功能已经生成但忘记检查。

实际请求2读HTML与windows.js；请求3读app.js和CSS前80行；请求4读它们尾部。
在构造请求4前，kept_rounds=1、omitted_rounds=1，第一次HTML/windows.js的源码已被移除。
请求5只保留app.js/CSS的真实工具结果，模型再次请求HTML/windows.js。
后面交替出现12815、11424、11539字节的上下文，反复读同一版本的同一组文件。
旧程序保留了读取范围及SHA256，但没有保留早期文件文本，因此“读过”不等于“目前能看到”。
只有最近一轮不被裁掉仍不足以完成多文件开发。连续相同轮检测无法捕获三组交替循环，
有写入后才启动的检查点也无法在从未写入时推进任务。不能通过增加次数解决记忆丢失。

正式成品代码没有minimize/restore函数或缩放控件。本轮无写入，不应直接补验期待新功能通过。
HTML的launcher-bar与CSS的launcher-area存在命名差异，但旧双窗口已经实测通过；
此处只记录源码观察，不直接手改产物，也不宣称这是读取循环原因。

## 修改内容

- harness/coding_tools.py：以文件完整SHA256为版本，缓存真实工具读到的行与完整写入的内容；
  连续行合并，标注是否完整。文件版本变化使旧内容失效，未读行不自动从磁盘补成“已读”。
  当前文件全部完整提供时只向模型提供write_file与run_check，避免继续重复读已提供内容。
- harness/run_d01.py：源码和事实作为明确标记的程序观察持久提供；旧聊天轮不再和源码反复竞争预算。
  原始原生请求/响应完整保存；程序记忆不伪装成模型tool_calls。保留近期失败及程序检查反馈。
  执行前校验动态工具白名单；重复检测能覆盖交替循环，源文件更改及非读取动作仍会重置。
- harness/client.py：每次生成前调用同服务/tokenize，检查count+输出预算+512安全余量<=max_model_len，
  工具声明及enable_thinking=false同步传给分词。分词与实际生成分别记录、计数，分词失败不提交生成。
  API Key不入日志；HTTP错误原文保留。分词渲染与生成可能有模板细节差异，因此仍预留余量，
  不宣称分词预检计数就是最终usage.prompt_tokens。
- harness/context_smoke.py：只读冻结成品、完整分页读取、构造新上下文并做在线分词预检，
  不生成或发布网页，不将它算成功能验收。
- tests/test_bootstrap.py、test_d01_progress.py、test_source_context.py：测试版本失效、完整/部分覆盖、
  可用工具策略、交替循环识别、分页只读预检、分词端点/余量/失败保护及独立计数。
- README及本记录：提供更新、预检与一次正式复测命令。

输入工作集字节保护上限32000并非模型token上限；实际生成前另行按服务分词计数检查。
未改window-controls任务与固定浏览器验收，没有提高工具或生成调用预算。

## 真实材料回归

重放原Trace前6次实际read_file，构造同一任务与原计划的新上下文：

- 四个源文件均完整保留，文本逐行与回传product一致。
- source_memory包含app.js、index.html、styles.css、windows.js。
- 可用工具为write_file、run_check；新请求14114字节。
- 原请求5的工具结果只有app.js和styles.css，缺少另两个文件的源码。
- 记录见outputs/d01-window-controls-review-20261217/replay-result.json。

47项离线测试全部通过。上述重放不请求模型、不改变失败运行、不等于DGX复测成功。
远程先运行context_smoke验证/tokenize及实际token余量；通过后只跑一次window-controls开发。
如果失败，保留分词及生成Trace；不清空旧记录，不把功能失败的耗时当优化收益。

接口依据：[vLLM 0.31.0分词协议](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/entrypoints/serve/tokenize/protocol.py)。
