# 2026 顶点课程

- [第一周：LLM 推理](week01-llm-inference/README.md)：入门课件、Transformers 推理调试脚本与课后作业。

- [第二周：LLM 应用开发](week02-llm-application/README.md)：应用开发与结构化输出课件、代码助手示例与自主拓展作业。

- [第三周：Agent 与 Tool Calling](week03-agent-tool-calling/README.md)：Minimal Agent 与 Tool Calling 课件、Agent v0 完整实现与调参对比作业。

- [第五周：Agent Memory、Tool 与 MCP](week05-agent-memory-tools/README.md)：Agent Memory 机制与架构、工具使用及 MCP 课件与参考资料。

- [第六周第 1 次课：Knowledge 与 RAG（10 月 13 日）](week06-1-knowledge-rag/README.md)：知识处理、检索与证据组织、Agent 检索、系统设计与评估，以及 Agent v1 开放式实践。

- [第六周第 2 次课：DGX Spark 本地部署与 vLLM](week06-2-dgx-local-serving/README.md)：在 Spark 上配置环境、用 vLLM 部署 Qwen3-1.7B，并通过启动参数观察内存、上下文与速度。

  - [DGX Spark 登录手册](dgx-spark-login.md)：账号登录、SSH 密钥、文件传输、Python 环境与共享模型。

- [第七周第 1 次课：模型服务与性能优化](week07-serving-and-optimization/README.md)：以 vLLM 为例，介绍组批与调度、并发与性能取舍、队列与请求管理，以及性能观测与调优思路。

- [第七周第 2 次课：vLLM Serving 指标与优化实测](week07-2-vllm-serving-metrics/README.md)：统一 TTFT、TPOT、ITL 与吞吐口径，使用评测脚本完成五组单变量对比实验。

- [第九周第 1 次课：KV Cache 与 Context（11 月 3 日）](week09-1-kv-cache-context/README.md)：缓存机制与资源开销、GQA 与 PagedAttention、前缀缓存和 Context 配置，以及 DGX Spark Serving 对比实验。

- [第九周第 2 次课：模型量化技术](week09-2-model-quantization/README.md)：权重与 KV Cache 的显存构成、量化的分类与作用范围、FP8 / W8A8 / W4A8 等主流方法，以及 KV Cache 量化。

- [第十周第 1 次课：模型量化实践与模型选择](week10-1-quantization-practice/README.md)：量化模型的加载与部署、DGX Spark 上 BF16 与 FP8 的同口径对比，以及基于性能、内存和精度的模型选择。

- [第十周第 2 次课：Agent Planning](week10-2-agent-planning/README.md)，以 LangGraph 为例介绍任务分解与显式计划、状态流转、恢复机制与幂等性，以及 Agent v2 项目衔接。

- [第十一周：Agent 评估与 Trace](week11-1-agent-eval-trace/README.md)，完成 Agent v2，在统一任务集上比较 Planning 前后的结果，提交评估指标与完整执行记录。

- [第十二周第 1 次课：计算优化](week12-1-compute-optimization/README.md)：Attention 前向的访存瓶颈，FlashAttention 的分块与 online softmax，PagedAttention 的分页读取与 split-KV，以及 RadixAttention 的前缀复用与缓存感知调度。

- [第十二周第 2 次课：上下文与缓存优化](week12-2-context-optimization/README.md)：Agent 上下文的开销、缓存复用、上下文压缩与工具结果摘要，以及计算与缓存两个方向的优化对比作业。

- [第十三周第 1 次课：多模态 Agent 入门](week13-1-multimodal-agent/README.md)，介绍视觉语言模型、视觉 token、图文对齐，以及图像和语音的输入与输出。

- [第十三周第 2 次课：多模态 Agent 工具调用](week13-2-multimodal-tools/README.md)，介绍如何从截图等观测生成工具参数、执行动作并核对结果。

- [期末大作业说明](final-project/README.md)：在 DGX Spark 上本地部署推理服务与 Harness，提供 Coding Agent 服务，包括主任务、统一评测、开发记录与提交要求，以及小组报告与个人报告模板。

[返回课程首页](../README.md)
