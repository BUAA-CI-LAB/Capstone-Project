# 第十三周第 2 次课 · 多模态 Agent 工具调用

- [课程课件](multimodal-agent-tool-calling.pptx)
- [小组作业（选做）](assignment.md)

本次课承接多模态 Agent 入门，讨论怎样把截图等观测转成工具参数、执行动作，并用新的观测核对结果。课堂实验在 DGX Spark 上读取报表截图，演示如何验证视觉模型读到了正确的行、列和单位。

## 课程内容

0. **从文本 Agent 到多模态 Agent**。了解图像、视频和语音保留了哪些信息，以及截图如何帮助 Agent 操作缺少开放接口的应用。
1. **多模态基座**。理解 Agent 的组成、动态高分辨率视觉编码和视觉定位，结合精度、延迟与部署资源选型。
2. **运行时闭环**。融合视觉和结构化观测，管理多模态记忆与上下文预算，并在执行后重新观察、核对结果。
3. **GUI 操控**。了解动作接口与 OmniParser 的元素编号，对比结构化屏幕解析和原生视觉模型预测动作的做法。
4. **具身智能**。以 OpenVLA 为例了解视觉与动作编码，并比较离散动作生成、扩散和流匹配。
5. **协议、编排与评测**。用 MCP 接入工具，用 A2A 协调 Agent。结合编排框架和公开评测，区分定位命中、任务完成与最终回答正确。
6. **小组多模态实验（选做）**。从图像输入、语音输入或语音输出等方向中选择一项，以本组已有任务验证接入效果。

## DGX Spark 实验示例

用 `Qwen2.5-VL-3B-Instruct` 接收一张模拟报表截图和问题「电商平台十月的份额是多少？请带上单位。」模型返回 **31%**，与原图中「电商平台 × 2026 年 10 月」的单元格一致。服务启动和调用命令见作业说明。

## 本周作业（选做）

沿用本组 Agent 或期末项目，为一项已有任务加入至少一种多模态输入或输出。从项目原有入口真实运行一次，用同一个运行编号关联媒体文件、各步调用的关键参数与返回值，以及最终答复或产物。每组提交一份简短实验报告和程序生成的原始 Trace，截止时间为 **12 月 20 日（周日）23:59**，提交入口为 **SPOC**。[作业与提交要求](assignment.md)

## 资料拓展

- **Agent 架构**　[Lilian Weng](https://lilianweng.github.io/posts/2023-06-23-agent/) / [GUI Agent 综述](https://arxiv.org/abs/2411.04890)
- **视觉基座与定位**　[Qwen2.5-VL](https://qwenlm.github.io/blog/qwen2.5-vl/) / [InternVL](https://github.com/OpenGVLab/InternVL)
- **屏幕解析与动作模型**　[OmniParser V2](https://www.microsoft.com/en-us/research/articles/omniparser-v2-turning-any-llm-into-a-computer-use-agent/) / [UI-TARS](https://github.com/bytedance/UI-TARS)
- **具身控制**　[OpenVLA](https://openvla.github.io/) / [π₀](https://www.physicalintelligence.company/blog/pi0)
- **协议规范**　[MCP](https://modelcontextprotocol.io/docs/learn/architecture) / [A2A](https://a2a-protocol.org/latest/specification/)
- **任务评测环境**　[OSWorld](https://os-world.github.io/) / [VisualWebArena](https://jykoh.com/vwa) / [AndroidWorld](https://github.com/google-research/android_world)

[返回课程目录](../README.md)
