# Step14续修：源码字节预算误拦截

## 原始观察（组员终端回传，完整Trace尚未提供）

运行20261218T064710924281Z-c61b114b，task=D02-filesystem。
初始验收通过d01_full_regression_passed，随后在filesystem_api_present等待4秒超时，
符合本轮尚未实现接口的初始状态。模型写出fs.js，4695字节，SHA256为
2fd468618ce1f4dfb1f917c7faa6e99c0f9a44af40a0c14abd44c54093e22d9f。
下一轮组装请求时触发source_memory_context_overflow；尚未提交第三次生成请求。

最终status=error、acceptance_passed=false。2次模型请求、2次token预检、11次工具调用
（9次程序读取、1次程序检查点、1次模型写入），total_tokens=11105，耗时224.993079秒。
没有新版功能验收通过的证据，不能断言fs.js实现正确或已接入HTML。
正式product未按成功流程发布；生成文件保留在该Trace的workspace/product。

## 根因和本次改动

1. harness/run_d01.py：将历史裁剪目标CONTEXT_BYTES=32000与完整源码观察的防异常上限
   SOURCE_MEMORY_BYTES=128000分开。超过32KB不再丢弃源码或立即停止；Trace同时记录
   实际字节数、历史目标和防异常上限。每次生成前仍由ModelClient调用/tokenize，
   要求输入token+输出预算+512余量不超过服务端max_model_len。未扩大模型上下文、KV或输出预算。
2. harness/context_smoke.py：新增--resume-run，先验证同阶段来源与原始写入记录，再复制并
   只读检查来源工作区，包括未发布fs.js；验证失败不能退回正式成品假装预检成功。
3. tests/test_d01_progress.py：新增大于32KB的源码保留、防异常上限、真实token超限阻断生成的测试。
4. tests/test_source_context.py：新增续修预检读取未发布文件、来源无效明确停止的测试。
5. README.md：补充修复包、75项离线测试、来源预检和精确续修命令。

本地75项离线测试通过。尚未对真实fs.js或DGX本轮浏览器功能独立验收，
新包不含product/.git/traces，不修改旧失败结果；从原运行续修，不从零重写。
若/tokenize提示真正token超限，保留原始结果再设计源码选择策略，不把扩大字节阈值说成解决了所有容量问题。
