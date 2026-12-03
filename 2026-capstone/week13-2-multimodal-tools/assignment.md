# 第十三周作业（选做）：为本组项目加入一种多模态输入或输出

## 任务

**本次作业为选做。** 参加的小组沿用自己的 Agent 或期末项目，在一项已有任务中接入至少一种多模态输入或输出，并记录一次真实运行的完整调用链。每组提交一份。只做输入或只做输出均可。

先选一个能核对结果的问题。例如，项目原来能按渠道查台账，现在让用户上传一张报表截图，问“电商平台十月的份额和台账差多少？”截图提供读数，原项目提供台账查询，两者共同决定答案。

| 可选方向 | 接入本组项目的例子 | 怎样判断这次运行成功 |
| --- | --- | --- |
| 图像输入 | 上传报表截图，由视觉模型或 OCR 读取指定单元格，再调用项目已有的查询工具核对 | 对照原图检查行、列、单位，再核对最终差值 |
| 语音输入 | 上传一段中文录音，由语音识别工具转写，再交给原 Agent 检索资料 | 回听录音，检查转写中的查询对象，以及 Agent 实际使用的参数 |
| 语音输出 | 让原 Agent 完成查询，把本轮答复交给语音合成工具，生成可播放的音频 | 播放音频，核对其中的对象、数值和单位与本轮查询结果一致 |

也可以选择适合本组项目的其他媒体形式，例如让数据分析助手输出一张基于本次查询结果绘制的图表。

## 实验模型

三个方向都可以沿用本组 Agent 的文本基座，例如 Qwen3-1.7B 或 Qwen3-8B。只需为选定的方向接入相应的模型或工具。

- **图像输入**：做截图问答或图表理解时，用 **Qwen2.5-VL-3B-Instruct** 接收图片和问题，把返回的读数交给 Agent 核对。模型在 DGX Spark 上的预定共享路径为 `/srv/spark/models/Qwen2.5-VL-3B-Instruct`。共享服务开放后可直接调用课程组公布的接口。如果任务只需识别图片中的文字，也可以用 Tesseract OCR 和中文语言包提取文本。[视觉模型说明](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct)
- **语音输入**：例如使用 **Whisper 多语种 `base`**。在 Spark 上离线运行时，需要提前准备 `base.pt` 权重并安装 FFmpeg。先把中文录音转写为文本，再把转写结果作为用户输入交给 Agent。[Whisper 模型与依赖](https://github.com/openai/whisper#available-models-and-languages)
- **语音输出**：例如使用 **eSpeak NG** 将 Agent 的最终答复合成为 WAV 文件。选用普通话语音（`cmn`）时，安装合成引擎及对应语音数据即可，无需下载神经网络模型权重。[eSpeak NG 支持的语言](https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md)

## 在 DGX Spark 上启动与验证推理服务

以下命令在 **Spark 的 Bash 终端**执行。使用 OCR、Whisper 或 eSpeak NG 的小组可以直接调用本地工具，继续使用项目原有的文本推理服务；如需启动 Qwen3-8B 文本服务，参照第十周的README进行操作。

### 终端 1 · 启动视觉服务

课程组启动共享实例时，以下示例使用 `8200`。小组自行启动时，把端口改为 `8100 + 组号`（如第 3 组用 `8103`）。先用 `ss -ltn` 确认端口空闲，用 `free -h` 查看统一内存的 `available` 列。若本组端口已有项目所需的文本服务，可保留它并使用课程组的共享视觉服务。

沿用第十周的 `~/venvs/vllm` 环境。首次配置见[第十周环境准备](../week10-1-quantization-practice/README.md#使用前准备)。确认模型下载完成后，在终端 1 执行：

```bash
source ~/venvs/vllm/bin/activate
export PORT=8200
export HF_HUB_OFFLINE=1
MODEL_DIR=/srv/spark/models/Qwen2.5-VL-3B-Instruct

vllm serve "$MODEL_DIR" --served-model-name week13-vl \
  --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
  --gpu-memory-utilization 0.20 --max-model-len 4096 --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image":1,"video":0}'
```

这组参数用于单张图片试跑，同时处理一个请求。等日志出现 `Application startup complete` 后，保持服务终端运行，再到终端 2 验证。

### 终端 2 · 发一张图片验证

另开一个 Spark 终端，重新设置与服务一致的端口。先检查 `/v1/models` 的返回值，确认其中的 `id` 与请求里要填的 `model` 一致，以下示例均为 `week13-vl`。

```bash
source ~/venvs/vllm/bin/activate
export PORT=8200
curl -fsS "http://127.0.0.1:${PORT}/v1/models"
```

将自己的报表截图保存为当前目录下的 `report.png`，把下方问题改为能从该图直接核对的问题。以下为示例。

```bash
import base64
import os
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url=f"http://127.0.0.1:{os.environ['PORT']}/v1", api_key="EMPTY")
image = base64.b64encode(Path("report.png").read_bytes()).decode("ascii")
content = [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    {"type": "text", "text": "电商平台十月的份额是多少？请带上单位。"},
]
reply = client.chat.completions.create(
    model="week13-vl", messages=[{"role": "user", "content": content}],
    temperature=0, max_tokens=128,
)
print(reply.choices[0].message.content)
```

对照原图核对回答中的行、列和数值，再把相同的调用接入项目的读图工具。自行启动实例的小组在实验结束后回到终端 1，按 `Ctrl+C` 释放资源。课程组的共享实例由启动者统一关闭。

## 实验与调用记录

1. **准备样例。** 写下用户任务、输入文件和成功标准。在项目原有入口接入新能力，记录实际使用的模型或工具。
2. **从用户入口运行一次。** 按执行顺序记录输入、每次模型或工具调用的名称与关键参数、实际返回值、下一步如何使用该返回值，直到用户拿到最终答复或媒体文件。用同一个运行编号关联日志和产物，媒体在日志中记文件名或相对路径即可。
3. **核对结果。** 打开本次运行的原图、录音或输出文件，按事先写下的标准核对。若中途失败，保留已执行步骤、报错和排查记录，标出调用链中断的位置。

下面是同一次核对任务的记录示意。数值来自课堂模拟数据，提交时换成本组程序产生的记录。

| 步骤 | 传入 | 实际返回或产物 |
| --- | --- | --- |
| 用户提交 | `report.png`、问题“电商平台十月的份额和台账差多少？” | 运行编号 `demo-01` |
| 读图工具 | `report.png`，提取“电商平台 / 2026 年 10 月”单元格 | 截图读数 24% |
| 台账查询 | `lookup_share(channel_id="ECOM", month="2026-10")` | 台账读数 26% |
| Agent 回答 | 截图 24%、台账 26% | “台账比截图高 2 个百分点。” |

## 提交内容

- **简短实验报告**（Markdown、Word 或 PDF）。注明组号与成员姓名、学号，说明原项目解决什么问题、新能力接在哪一步，以及样例是否达到成功标准。引用一条实际调用记录支持判断。
- **原始 Trace**。提交程序生成的 JSON、JSONL 或文本日志，使读者可以从样例追踪到最终结果。使用脱敏材料，提交包中省去模型权重、虚拟环境和访问凭据。

截止时间为 12 月 13 日（周日）23:59，提交入口为 SPOC。

## 提交前自查

- 从本组项目入口执行给出的命令，能否找到本次使用的图片、录音或生成文件？
- 沿同一次运行的日志，能否指出哪一步读入了媒体，或哪一步把项目结果转成了媒体？
- 打开样例和产物，能否独立核对报告里的结论？
