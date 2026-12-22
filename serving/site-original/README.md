# Spark 服务配置

在组内环境中启动服务。本项目的本地模型位置为 /home/group1/CobzaAgent/models/Qwen/Qwen3.8-27B。本脚本使用组内已安装的 vLLM 0.32.0。

- `bash serving/serve.sh off` 关闭前缀缓存。
- `bash serving/serve.sh on` 开启前缀缓存。

两种命令都绑定 127.0.0.1:8101，分别运行，保持 BF16、32,768 token 上下文、8 GiB KV 预算、并发 1 与 eager 模式一致。首次实验的启动脚本与日志按轮存入 runs。页面开发、缓存提示顺序对照和当前日常工具对照使用开启缓存的服务。课程官方十题的开关对照应在两种配置各跑一次并保存独立 Metrics。
