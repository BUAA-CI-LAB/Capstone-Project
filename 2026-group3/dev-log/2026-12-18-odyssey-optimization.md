# Step19：办公任务Harness优化版

## 问题与范围

依据原始基线1/5结果及Trace，处理跳过用户历史约定、逐条读取无进展、
历史裁剪丢失早期证据、规划使用不存在的工具，以及median支持缺失。
不改桌面product、模型服务、官方kit、评分器、原任务或已运行结果。
不使用题号、参考答案、具体任务专用路径或隐藏判定条件。

## 文件与变更

- harness/office_optimized.py（新增）：通用跨会话检索与邻近问答、真实证据缓存、
  带来源与版本的持久证据视图、历史限额、执行预算提示和优化工具声明。
- harness/office_agent.py：新增显式profile选择、规划前检索与真实工具信息、
  优化证据视图、容量预检缩小视图及自动/模型工具调用独立统计；baseline原策略保留。
- harness/office_tools.py：call增加origin记录（默认仍model）；arithmetic可选median，
  只由优化工具开启，baseline仍维持原计算能力。
- harness/eval_odyssey.py：新增--profile baseline/optimized（默认baseline），
  批次汇总profile与两类工具计数。
- evaluation/compare_odyssey.py（新增）：操作员独立比对执行与已返回判定结果，
  检查任务、历史、输入文件、模型/地址、预算一致；不读取隐藏判定配置。
- tests/test_office_optimized.py、tests/test_office_comparison.py（新增）：21项回归。
- docs/ODYSSEY_OPTIMIZED.md（新增）、README.md、docs/ODYSSEY_QUICKSTART.md：
  新目录复测、独立判定、比较与打包说明。

## 固定条件与真实计数

仍为24次模型调用（含规划）、48次工具、2048执行请求输出token、384规划输出token、
600秒请求与2400秒任务上限。自动三次历史检索均计入48次工具，origin=harness，
不伪装成模型自己调用。历史最多12次，含自动检索；末8次模型请求不再开放历史工具。
完整缓存存Trace/evidence-cache.json；发给模型的视图有界并明确标示裁剪和续读偏移。
所有缓存内容来自实际工具观测，工作笔记仍标为模型自述。
源文档变更会使旧缓存标current_version=false，只有真实读回当前哈希才计verified。

这是检索/记忆/执行及通用计算工具的组合调整，不能声称单一参数因果。
保持原Step18压缩包与远程基线Trace源码快照，以便回溯。

## 验证

154项本地测试通过，涵盖原133项和新增21项；没有放宽旧断言或修改判定器。
五题新准备的真实输入在本地完成自动检索、所有文档读取和证据视图构造，
输入哈希保持不变；原基线结果可由新比较器正确读取。
本地记录outputs/office-optimized-input-check/verification.json。
没有进行真实优化版模型调用或预填分数。真实得分、性能与失败原因待DGX复测。
