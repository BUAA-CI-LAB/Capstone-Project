# group3：本地Coding Agent与网页桌面系统

小组：group3。

## 当前阶段

2026-12-14：完成项目目录、模块需求、接口约定和验收清单的初版准备。
根据组员回传，Spark模型列表和一次普通聊天已通过；观察记录见serving/observed_deployment.json。
本地新增最小模型客户端、Trace、只读list_files工具和两轮协议小测，8项离线测试通过。
该客户端尚未在Spark复测；完整Harness、浏览器自动验收、桌面产物和统一评测尚未实现。
需求中的验收条目是待实现的检查标准，不表示已经通过。

## 项目要完成什么

1. 在课程DGX Spark上部署指定模型服务。
2. 自行实现命令行Harness，调用本地模型，执行文件操作、命令和浏览器检查。
3. 由Harness调用本地模型，分模块生成、运行、自检和修复网页桌面代码。
4. 完成OdysseyBench与AppWorld的固定10题，使用官方判定。
5. 至少进行一项计算或缓存方向的优化对比，保存两层Trace、Git历史和开发日志。

主任务代码生成应遵守课程来源要求。人员准备Harness、工具、模块需求和只读验收；
product/中的主任务产物由本组Harness调用本地模型生成，不能通过外部助手预先生成成品。

## 目录

- `serving/`：已收到的环境观察，原始启动日志仍待组员回传。
- `harness/`：已实现模型客户端、Trace与最小工具小测，完整执行循环后续补充。
- `tests/`：不调用模型的离线回归测试。
- `tasks/`：模块需求与人工准备的验收清单；后续存放只读自动验收脚本。
- `docs/interfaces.md`：模块共用接口和测试定位约定。
- `product/`：桌面产物目录，当前为空。
- `eval/`：待接入的官方评测适配与评分结果。
- `traces/`：每次远程小测新建一个目录，保存原始请求、响应、工具和指标快照。
- `dev-log/`：随开发更新的过程记录。

实现与测量步骤见 `PROJECT_PLAN.md`。

## 下一步：客户端和工具协议小测

本阶段只使用Python标准库，不需要安装新的依赖。保持终端A的模型服务运行，
在终端B的项目根目录执行：

```bash
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -v
python -m harness.smoke --base-url http://127.0.0.1:8103/v1 --model group3-desktop-fp8
```

第一条测试不连接模型。第二条小测固定最多两次模型请求和一次只读目录操作：
模型提出list_files，程序真实列出product目录，回填结果，再让模型组织简短回答。
它验证客户端与工具协议，不生成桌面代码，不算D01验收或统一评测结果。
此小测使用命名工具选择，后续完整Agent的自主工具选择尚未验证。

### 怎样看结果

- 终端打印Trace目录及summary，正常为status=protocol_pass、llm_calls=2、tool_calls=1。
- 人工检查answer是否忠实反映tool_result；protocol_pass仅代表有限协议检查通过。
- 每次结果位于traces/smoke/<UTC时间与随机编号>/，不覆盖旧运行。
- events.jsonl保存模型和工具事件；llm-*.request.json保存完整请求；
  llm-*.response.body保存原始响应字节，*.error.body保存HTTP错误正文。
- metrics-before.txt和metrics-after.txt为同服务/metrics原始快照。采集失败会记事件，
  不将其伪装为成功，也不直接将整个共享服务计数归因于本次请求。
- 本阶段非流式，仅记录请求耗时；TTFT、TPOT为null，未测，不能当作性能评测。
  在正式性能运行前另加流式计时与周期采样。
- API Key只从环境读取，不写入请求日志或配置。不要把真实密钥写入任务消息。

出现错误时先保留整次Trace目录，不反复批量重试。回传summary.json与对应错误正文。
服务器当前已有的serving/logs和serving/checks保留，不清理或覆盖。

## 第一个开发目标

先在D01窗口管理中验证最小开发流程：模型通过工具实际写文件，
浏览器打开页面、操作一个窗口并返回检查结果；若失败，Agent读取真实报错继续修复。
然后完成D01全部验收，再推进D02、D03、D04。
不要求为了演示而制造失败；成功、失败和预算终止都如实记录。

## 资料依据

- [课程期末项目仓库](https://github.com/BUAA-CI-LAB/Capstone-Project/tree/master/2026-capstone/final-project)
- 用户提供的《顶点课程期末大作业》PDF。
- [课程开发日志模板](https://github.com/BUAA-CI-LAB/Capstone-Project/blob/master/2026-capstone/final-project/开发日志模板.md)

模型名称、提交入口和截止时间以课程最新通知为准；远程验证范围按实际回传记录说明。
