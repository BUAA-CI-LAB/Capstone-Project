# 模型客户端与工具协议准备：2026-12-14

## 已收到的远程观察

组员回传：模型快照配置与66个索引分片均能找到；/v1/models返回group3-desktop-fp8，
上下文上限16384；普通聊天返回“本地模型服务连接成功。”，finish_reason=stop，
输入23、输出7、合计30 token，reasoning_tokens=0。
请求ID：chatcmpl-8b6e317a808780fc。
以上来自用户粘贴，实际服务器原始文件在serving/checks中，完整启动日志尚待回传。
目录名称与模型内部架构标识分别记录，不手工改动权重配置。

此前根据ps查不到PID推断进程结束不充分。后续以实际接口和日志确认本组服务状态，
不将不可见PID简单认定为其他组或已退出，不根据该推断停止任何进程。

## 本次本地改动

- harness/client.py：标准库HTTP客户端，显式关闭thinking，保存请求、原始响应、
  HTTP错误正文、usage和请求ID；不自动重试。
- harness/trace.py：独立运行目录、UTC与单调时间、追加事件。
- harness/smoke.py：固定两次请求和一次真实只读list_files工具，记录参数和Observation。
- tests/test_bootstrap.py：8项离线测试，覆盖400正文、超时、坏JSON、token、
  只读目录参数限制、原生工具回填、回答截断和metrics端点。
- serving/observed_deployment.json：汇总已收到的远程观察，不冒充服务器原始日志。

## 验证范围

本地8项离线测试通过。测试HTTP响应使用替身，不是本地连接Spark的结果。
客户端与原生工具小测尚待组员执行，不能预写远程通过。
本阶段非流式，TTFT/TPOT保持null；指标前后快照仅保存原文，不做因果归属或性能结论。
尚未实现完整规划循环、写文件、Shell、浏览器、D01产物和官方评测。

## 下一步

上传step03准备包，运行离线测试和一次小测，回传summary及必要Trace。
通过后准备写文件工具、隔离执行和D01浏览器自动验收。
