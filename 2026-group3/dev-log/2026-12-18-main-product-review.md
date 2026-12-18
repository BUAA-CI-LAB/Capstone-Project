# D01-D04成品独立材料核对

已收到desktop-main-success-materials.tar.gz，完整gzip校验通过，独立解包到
outputs/desktop-main-review，不覆盖开发目录的product。归档SHA256为
c708ac37dbdcab8f2bcf84488ac89ff66ec4e2d0079fd5140c68abc249715d8c。

Git bundle经verify/fsck校验，28次提交；14个正式成品文件与0da8fc4...Git树及成功Trace
工作区逐字节一致。运行时源码快照对应manifest版本，完整父来源、快照和写入记录验证通过。
最后验收含7层passed结果且无页面/控制台错误，虚拟文件设置前后及刷新后相同；
summary的5次模型、5次预检、14次工具与46540累计token均与原始事件相符。
具体证据保存在审核目录verification-result.json与成品核对记录.md。

已查看真实截图：功能可展示，但计算器按键一行挤放、编辑框偏小、控件样式较基础，
后续可由本地模型做局部视觉整理并完整回归。没有在本地改写网页实现，也没有本地浏览器复跑或官方评分。
本次成功材料由“终端回传待复核”推进到“源码/Git/原始检查/截图已核对”，仍保留人工复核范围说明。

另核对课程仓库README及odyssey-lite说明：OdysseyBench 5题使用课程免Docker包即可在DGX运行，
不要求在组员电脑安装Office软件。修正PROJECT_PLAN原有平台描述，未更改过去原始运行记录。
官方统一评测、非流式缺失的TTFT/TPOT采集、同负载优化对比和报告演示仍待完成。
