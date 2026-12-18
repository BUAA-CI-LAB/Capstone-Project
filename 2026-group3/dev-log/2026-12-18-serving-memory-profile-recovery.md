# vLLM内存测量波动：恢复服务的拟用配置

状态：仅准备建议，尚未收到新配置启动成功结果，不能作为已运行环境填写。

回传vllm-20261218-033016.log：权重加载27.64 GiB、226.8961秒，
在KV空间自动测量阶段失败。空闲内存由45.96变为85.78 GiB，
违反该版本init_free_memory >= free_gpu_memory的断言，服务未就绪。
不能将本次归类为模型权重加载失败或直接OOM，不能确定是哪个进程释放了内存。

后续状态：8103连接失败，未查到group3的vLLM进程；MemAvailable约48 GiB，
另有VLLM::EngineCore占用61253 MiB，GPU利用率96%。不得结束不明归属进程。

拟在原启动配置上增加--kv-cache-memory-bytes 4294967296（4 GiB），
固定KV分配，避开以空闲内存前后差值自动推导KV容量的路径。仍有模型预热及其他启动检查。
保留--gpu-memory-utilization 0.35：启动前request_memory仍按该比例校验空闲内存，
约42.59 GiB；显式KV参数会替代自动KV容量计算，不能再把0.35当作严格运行总内存上限。
权重、激活、CUDA上下文等还会占用内存，4 GiB不是整个服务占用。
当前48 GiB只是某次快照，不能保证后续启动一定成功。

实际模型/别名/端口/上下文/eager/批处理预算/工具解析设置保持原值。
先用当前安装环境的help确认参数存在，再在原服务tmux会话只启动一个实例，
保存新日志；服务就绪后验证/v1/models及/tokenize，再继续step13的贴靠续修。
该缓存配置调整属于开发阶段恢复措施，未测吞吐或延迟收益，不能据此宣称性能优化。
正式性能实验应固定相同缓存设置再做单变量对比。

依据：[vLLM缓存参数](https://docs.vllm.ai/en/v0.31.0/configuration/engine_args/#--kv-cache-memory-bytes)、
[固定KV路径及内存测量](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/gpu_worker.py)、
[启动空闲内存校验](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py)。

## 后补：固定4 GiB的实际启动仍失败

收到vllm-fixedkv4g-20261218-045235.log：kv_cache_memory_bytes=4294967296已被正确识别。
日志时间04:52:57，在init_device -> MemorySnapshot -> torch.accelerator.get_memory_info处报
torch.AcceleratorError: CUDA error: out of memory。没有进入权重加载及KV分配阶段。
这是比前一次内存测量断言更早的失败，不能说固定KV参数无效或只是4 GiB缓存不够。
04:32:40快照约48 GiB可用距离本次启动约20分钟，不代表启动时仍有同等余量。
下一步暂停反复启动，采集当前资源/进程归属，协调空闲时段；不结束其他组进程、不重启设备。
配置恢复成功之前，不将其填作实验可用服务或性能数据，step13工作区及来源记录继续保留。
