# 开发日志：00 · Harness 骨架搭建与自测

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 组号与成员 | 第 2 组（吴承儒、姜楠翔、杜选政） |
| 主任务 | 3D 滚动网站（Three.js 实景建筑漫游） |
| 模型与精度 | Qwen3.8-27B，FP8（共享目录只读挂载） |
| 推理服务 | vLLM 0.31.0，端口 `8102`，`serving/start_baseline.sh` / `serving/start_optimized.sh` |
| Harness 版本 | v0.1.0 |

## 五、Harness 迭代记录

| 日期 | 改动 | 动机（对应的失败案例） | 效果 | 提交 |
| --- | --- | --- | --- | --- |
| 2026-12-08 | 调研并精简借鉴 6 个开源项目，完成 `harness/`、`serving/`、`eval/` 基础骨架 | 从零构建全面且简洁、符合 Spark 显存与沙箱规范的本地 Coding Agent | 全部零 GPU 单元测试通过，支持两层 Trace 与双评测复用 | initial commit (main) |

### 开源参考说明（供课程报告注明来源）

- `SWE-agent/mini-swe-agent`：借鉴异常熔断上限与 `os.killpg` 进程组超时强杀；
- `shareAI-lab/learn-claude-code`：借鉴 `TodoManager` 轻量规划与三层上下文压缩；
- `HKUDS/OpenHarness`：借鉴路径穿越防护 `Path.resolve().is_relative_to()` 与流式客户端思路；
- `Aider-AI/aider`：借鉴 `SEARCH/REPLACE` 局部修改协议与模块通过后自动 Git Commit；
- `huggingface/smolagents`：借鉴工具调用与代码执行统一循环及计时/Token 统计结构；
- `QwenLM/Qwen-Agent`：借鉴 Qwen3 工具调用格式兼容与无外部向量库本地检索思路。
