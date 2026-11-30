# 第十三周第 1 次课 · 多模态 Agent 入门

- [课程课件](introduction-to-multimodal-agents.pptx)

## 课程内容

1. **视觉语言模型的结构**。以 PaliGemma 和 LLaVA 为例，了解视觉编码器、投影层和语言模型的分工，区分视觉序列的长度和向量的宽度。
2. **图像输入与视觉 token**。从 ViT 切块出发，理解 Qwen2.5-VL 的动态分辨率、空间合并和时空位置表示，以及视觉 token 数如何影响 Prefill 和 KV Cache 开销。
3. **图文对齐与视觉指令微调**。观察 CLIP 怎样学习匹配的图文表示，再比较原版 LLaVA 在特征对齐和指令微调阶段各更新哪些模块。
4. **多模态消息与输出核对**。把图片和问题放入同一条消息。读表时核对行、列与金额，视觉定位时把坐标画回原图，视频问答时回看对应片段。
5. **视频、语音与 Agent 行动**。判断问题需要画面、时间顺序还是语音线索，了解 Qwen2.5-Omni 的音频输入与语音输出。以 Magma 的界面操作为例，了解 Agent 如何定位目标、调用工具并通过新画面检查结果。

## 资料拓展

- [Hugging Face · Vision Language Models Explained](https://huggingface.co/blog/vlms)
- [Google Developers · PaliGemma 架构](https://developers.googleblog.com/en/gemma-explained-paligemma-architecture/)
- [Qwen · Qwen2-VL 中文技术博客](https://qwenlm.github.io/zh/blog/qwen2-vl/)
- [Qwen · Qwen2.5-VL 表格、定位与视频案例](https://qwenlm.github.io/blog/qwen2.5-vl/)
- [OpenAI · CLIP 图文对齐](https://openai.com/index/clip/) 与 [LLaVA 原论文 §4.2 · 两阶段训练](https://arxiv.org/html/2304.08485v2#S4.SS2)
- [Google Research · Neptune 长视频理解评测](https://research.google/blog/neptune-the-long-orbit-to-benchmarking-long-video-understanding/)
- [Qwen · Qwen2.5-Omni 中文技术博客](https://qwenlm.github.io/zh/blog/qwen2.5-omni/)
- [Microsoft Research · Magma 多模态 Agent](https://www.microsoft.com/en-us/research/blog/magma-a-foundation-model-for-multimodal-ai-agents-across-digital-and-physical-worlds/)

[返回课程目录](../README.md)
