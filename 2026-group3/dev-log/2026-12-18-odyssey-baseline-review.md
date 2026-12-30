# Odyssey五题基线复核

收到odyssey-baseline-r1-materials.tar.gz，保留原件并解压副本复核。
源码版本b47d065cafa8a370e5dcf5ca5290b263f0b7a877，独立评分1/5通过；
两题模型正常结束，三题达到24次模型请求上限，非服务超时。
总耗时1342.5974秒、85次模型请求、126次工具调用、321090 token。
674次周期metrics采样及10份前后快照全部成功，模型请求错误/截断均0。
存在一次不支持median的计算工具错误；最终中位数题实际写入81并通过。

失败集中在不检索历史约定、逐条读取历史耗尽额度，以及早期证据被裁剪后没有保留笔记。
三题耗尽预算任务的model_working_notes为空，没有报告或邮件产物。
当前仅做复核和文档记录，未修改Agent、评测任务或返回产物。
后续优化需使用通用证据提取、约束保留、成组检索和预算管理，保持新旧目录独立。
详细记录：outputs/odyssey-baseline-r1-review/基线核对记录.md；
机器核验数据：outputs/odyssey-baseline-r1-review/verification.json。
