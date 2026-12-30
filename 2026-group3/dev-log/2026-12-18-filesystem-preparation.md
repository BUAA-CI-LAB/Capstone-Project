# Step14：共享虚拟文件系统准备

人员制定接口、验收和Harness接入；不编写product的文件系统实现，不调用远程模型。

## 本次变更

- tasks/D02-filesystem.md：细化五个同步接口、返回结构、路径/类型错误、覆盖语义、版本化持久化与本轮范围。
- docs/interfaces.md：同步明确契约，后续应用复用同一接口。
- harness/check_filesystem.py：执行完整D01回归，再做公开数据API测试；使用运行时随机目录和正文，
  检查读写、列举、刷新、错误不损坏数据、删除和独立存储，保留调用、真实返回、截图及浏览器Trace。
  这不是文件管理器/记事本/终端的UI验收；页面数据层与应用UI的范围分别记录。
- harness/stages.py：统一阶段、任务文件、固定检查器和Trace目录；保留全部D01旧目录。
- harness/run_d01.py、harness/coding_tools.py、harness/context_smoke.py：从公共阶段表读取配置，加入filesystem；
  新阶段先由程序真实读取现有源码并检查，分别记录程序动作与模型动作。
- harness/run_task.py：通用命令入口，复用原编码循环；旧run_d01入口兼容。
- harness/finalize_d01.py：D02续修验证同样核对原始写入事件、起始快照及实际文件，拒绝来源被修改。
- tests/test_filesystem_stage.py：新增8项接口检查器、阶段路由、来源验证与新阶段完整调度测试。
- README.md：上传、离线检查、上下文预检、实际开发与结果查看命令。
- dev-log/2026-12-18-window-snap-success.md：按终端回传记录Step13实际结果与人工干预。

本地70项离线测试通过；不能把它们当作本地模型生成或真实D02浏览器验收。
远程按README先确认上下文预检通过，再运行一次filesystem阶段；失败保留Trace后具体定位。
提交包排除product、.git、traces、模型、环境和服务运行日志；不会覆盖服务器成品或历史。
