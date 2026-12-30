# window-controls断点续修通过

记录日期：北京时间2026-12-18。依据为组员回传终端结果，完整成功Trace及截图尚待回传复核。

## 来源与本次执行

- 来源失败运行：20261217T131747581730Z-3266f5ab，原状态仍保留budget_exhausted。
- 本次续修运行：20261217T170140354008Z-aafc8e3c。
- 人员定位提示：最小化点击后仍可见，检查最小化/恢复按钮与已有管理函数的事件绑定。
- Harness读取继承的五文件工作区并重验，确认原失败；随后模型规划、修改app.js、调用固定验收。
- 模型写入app.js：3492字节，SHA256=e81f9150e05b30e24fd32d53959e2d6a21dcb33a1f3471a8dfc9834908900eec。
- 最终task=D01-window-controls，status=passed、acceptance_passed=true。
- 正式产物提交：902f7ec13c87c577751aece4009e5cdfbc9b045d。

## 指标及正确解释

| 字段 | 回传值 |
|---|---|
| llm_calls | 3：规划、修改、验收工具请求 |
| tool_calls | 10 |
| harness_read_calls | 7 |
| harness_checkpoints | 1 |
| model_tool_calls | 2：write_file、run_check |
| check_runs | 2：初始失败重验、修改后通过 |
| total_tokens | 15886，含全部生成请求的输入和输出 |
| tokenize_calls | 3，独立预检，不算模型生成调用 |
| latency_s | 164.6739，约2分45秒 |
| ttft_s / tpot_s | null，非流式未测 |

工具9和10并非模型进行了十次自主决策；前八次包括7次程序读取和1次程序验收。
本轮是有人提供故障定位的断点续修成功，不能描述成从零开发全部窗口功能只用了约165秒。
原始约892秒失败运行和本次约165秒续修的起始状态、输入与执行策略不同，不作单变量性能对比。

## 范围与下一步

固定验收已报告通过：双窗口回归、两窗缩放/最小尺寸、最小化/恢复、恢复几何状态及层级、恢复后拖动。
需要人工核对本轮check-002/result.json、截图及最终源码，不能把终端回传当成本地独立浏览器复测。
当前正式product已自动发布并Git提交，不需要再次调用finalize_d01或重复运行该阶段。
下一步准备左右贴靠及完整D01回归；D01完成后再推进共享虚拟文件系统、应用与桌面设置。
本条仅记录结果，没有编写或修改主任务HTML/CSS/JS。

## 后补：完整回传材料已核对

收到d01-window-controls-success.tar.gz，6136987字节，80个文件，gzip完整读取及CRC校验通过。
SHA256=b789166eb64a891a336b66bb5fa8c63b653b54eada1674cf3f607e04b2db380e。
核查副本与verification-result.json位于outputs/d01-window-controls-success-review-20261218。
正式product、运行工作区及module_commit记录的五文件哈希一致；usage合计15886，工具来源计数一致。
固定验收源码与本地准备版本逐字节一致；已查看最小化和恢复截图，与result几何断言相符。
最终app.js实际补了最小化及恢复事件绑定，并在拖动处理中排除了最小化按钮。
check-002/result.json两窗均从480×300拖大到580×360，再缩到320×200；
恢复后尺寸位置保持，重开后可拖动，page_errors和console_errors为空。

成功包origin-*保留了上一失败运行的完整manifest和事件副本，与之前部分恢复的events相同。
结合旧工作区已完整恢复的五个文件，在单独核查目录恢复来源链元数据，未补造缺失字段；
source_workspace递归验证原始写入和续修继承哈希通过。原截断压缩包仍保留，未宣称它完整。
成功包不含.git，未独立验证Git对象；本地没有重新执行浏览器，审核依据是源码、实际断言和截图。
