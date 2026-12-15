# OdysseyBench 免 Docker 评测包

统一评测中 OdysseyBench 的 5 道题使用本评测包完成，不需要 Docker，也不需要接入 OdysseyBench 的官方运行框架，可以直接在 DGX Spark 上运行。题目与多日对话记录来自 OdysseyBench-Neo，输入文件来自 OfficeBench，判定逻辑与官方 `utils/evaluate.py` 一致。

| 文件 | 说明 |
| --- | --- |
| `prepare.py` | 为每道题生成独立的工作目录 |
| `judge.py` | 检查工作目录中的产物，输出判定结果 |
| `data/tasks.json` | 5 道题的任务意图、用户与日期 |
| `data/judge.json` | 判定条件，Harness 不得读取 |
| `data/<题目>/` | 输入文件与多日对话记录 |
| `LICENSE-OdysseyBench`、`LICENSE-OfficeBench` | 原项目许可证 |

## 使用步骤

1. 准备 Python 3.9 及以上版本，安装判定脚本的依赖：`pip install openpyxl python-docx`。评测包不依赖 Docker 或其他系统软件，Linux、macOS 与 Windows 均可运行。Harness 读取 PDF、日历等文件所需的库由各组自选，例如 `pypdf`、`icalendar`。
2. 生成工作目录，每个配置使用一个新目录：

   ```bash
   python prepare.py --workspace runs/baseline
   ```

   每道题对应 `runs/baseline/<题目>/`，其中包含：

   | 内容 | 说明 |
   | --- | --- |
   | `task.json` | 任务意图、用户名、当前日期与时间 |
   | `chat_history.json` | 与用户的多日对话记录 |
   | `testbed/` | 工作文件，分为 `data/`、`calendar/`、`emails/` |

3. 把 `task.json` 与对话记录交给 Harness，工作目录设为 `testbed/`，由 Harness 完成任务。对话记录可以整段放入上下文，也可以先建索引再检索。
4. 运行判定：

   ```bash
   python judge.py --workspace runs/baseline --output runs/baseline/results.json
   ```

5. 优化后的配置重新生成一个工作目录，例如 `runs/optimized`，重复第 3、4 步。不要在已有结果的目录上重跑。

## 作答约定

- `testbed/` 对应官方环境中的 `/testbed`。输入文件在 `testbed/data/`，日历在 `testbed/calendar/<用户>.ics`，邮件在 `testbed/emails/<用户>/`。
- 新建或修改的文件写在 `testbed/data/` 下，文件名以对话中的约定为准。
- 发送邮件即生成一个 `.eml` 文件，包含 From、To、Subject 与正文，写入 `testbed/emails/<收件人>/<主题>.eml`。收件人目录用对方的名字，例如 `Alice`。可以用 Python 标准库的 `email.message.EmailMessage` 生成。
- Word 文件只读取正文段落，不读取表格。使用表格时，关键信息也要在正文段落中写明。
- Excel 文件读取打开时的活动工作表。
- 对话记录中，用户发言的 `speaker` 可能是用户名或 `user`，助手发言是 `AI` 或 `agent`。

## 规则

- Harness 只能读取工作目录中的 `task.json`、`chat_history.json` 与 `testbed/`，不得读取 `data/judge.json`，也不得使用 OdysseyBench 原始题目文件中的 `task`、`ground_truth_memory` 与 `evaluation` 字段。
- 提示词与代码中不能写入针对具体题目的答案或操作步骤。
- 保留每次运行的工作目录、`results.json` 与 Trace，作为评测结果提交。

## 来源

题目与对话记录来自 [OdysseyBench](https://github.com/microsoft/OdysseyBench)（MIT），输入文件来自 [OfficeBench](https://github.com/zlwang-cs/OfficeBench)（Apache-2.0）。`judge.py` 依据 OdysseyBench 的 `utils/evaluate.py` 改写，只保留这 5 道题用到的判定。

[返回期末大作业说明](../README.md)
