# 统一评测官方判定结果（正式十题批次 `final-20261221T161710Z`）

本目录保留同一次本地推理服务（Qwen3.8-27B FP8，vLLM 0.31.0）串行执行 10 道固定题目的官方判定结果脱敏归档：

- [`odyssey_final-20261221T161710Z.json`](./odyssey_final-20261221T161710Z.json)：课程免 Docker 评测包 `judge.py` 对 OdysseyBench 5 道题目的官方判定结果（通过 **4/5**，`3-1/neo/0` 未通过）。
- [`appworld_final-20261221T161710Z.json`](./appworld_final-20261221T161710Z.json)：AppWorld 官方 `appworld evaluate` 对 5 道题目的判定汇总与逐题断言计数摘录（通过 **5/5**，共 21/21 项官方检查通过）。

逐题步数、Token 用量、耗时与同批次服务层指标（TTFT、TPOT、吞吐、前缀缓存命中率与峰值内存）详见：
- [`../../dev-log/08-正式十题评测.md`](../../dev-log/08-正式十题评测.md)
- [`../../dev-log/08-正式十题逐题表.csv`](../../dev-log/08-正式十题逐题表.csv)
- [`../../dev-log/08-正式十题指标.json`](../../dev-log/08-正式十题指标.json)

> 按课程安全要求，公开代码仓库不包含 AppWorld 解密测试集（`appworld_data/`）、对话输入原件与原始运行目录；双层关联 Trace 与算子对照原始数据随 SPOC 平台提交包归档。
