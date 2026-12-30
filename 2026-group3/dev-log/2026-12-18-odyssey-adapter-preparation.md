# Step18：Odyssey-lite接入准备

## 来源和原有版本

保留桌面功能基线0da8fc4...，不改product。课程源码固定6937df668d08914e15364cb5beb08444130f3055。
完整复制官方kit的19个文件，602745字节，逐文件Git blob SHA校验且保留两项许可证。
评分配置仅作为独立判定器的原始附件传输/校验，没有读取或利用其条件设计提示词或答案；
Agent的工具边界只包含单题testbed及独立历史读取工具，没有评分路径、Shell或任意代码执行。

## 修改文件

- harness/stream_client.py：复用原ModelClient容量预检、usage和端点配置，新增SSE原样记录、
  原生工具片段拼接、客户端TTFT/TPOT/块间隔、明确超时/不完整流和缺失usage处理。
  多次容量预检使用不同文件编号，不覆盖已记录请求。
- harness/office_history.py：解析通用多会话历史，保留发言人/日期/索引，词项检索和精确分页读取。
- harness/office_tools.py：受限工作目录内的文档读写、Excel更新、Word正文、本地模拟邮件、
  ICS文本局部更新、算术/日期与模型工作笔记；工具参数/错误/真实变更哈希完整记录。
- harness/office_agent.py：规划与原生工具循环，独立输入快照/任务锁/源码版本/预算/实际产物，
  历史检索和保留笔记的上下文管理；模型结束标model_completed，不冒充官方通过。
- harness/service_sampling.py：独立约2秒采样本组/metrics，保留UTC/单调时间和错误，密钥不写日志。
- harness/office_smoke.py：随机合成数据的两轮流式原生工具协议验证，不使用正式题目答案。
- harness/eval_odyssey.py：逐题执行、独立Trace与汇总；不读取判定配置、不向模型反馈分数。
- evaluation/prepare_odyssey.py：操作员侧依赖检查、官方文件哈希核验、独立新工作目录准备，
  与Agent执行分离；不覆盖旧输入或重用已执行任务。
- requirements-office.txt、config/odyssey_sources.json：CPU文档依赖和官方附件版本清单。
- harness/run_d01.py：沿用原Git预记录函数，新增办公代码/配置路径，桌面逻辑保持兼容。
- tests/test_stream_client.py、test_office_tools.py、test_office_agent.py、test_office_setup.py、
  test_service_sampling.py：新增30项测量、隔离、真实文档产物、预算/单次工作区与采样测试。
- docs/ODYSSEY_QUICKSTART.md、README.md、.gitignore：说明远程流程、口径和附件边界。

## 验证与限制

原有103项加新增30项，共133项离线测试通过。本地官方prepare.py已生成五题；
通用读者读取所有输入PDF、Excel和ICS成功，历史分别解析为358—466条发言，未运行模型或判定。
独立输入验证保存在outputs/office-kit-integration/verification.json。
本地工具依赖版本为openpyxl3.1.5、python-docx1.2.0、pypdf6.21.4；远程实际版本将写入manifest。
没有预填正式分数、性能改善或远程协议成功。AppWorld本版本尚未接入，后续单独推进。
下一步依赖/133项测试→合成流式协议→一道真实任务，再以新输入目录做五题基线和独立评分。
