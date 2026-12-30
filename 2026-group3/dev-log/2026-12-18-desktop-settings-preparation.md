# Step17：程序坞、主题与背景设置准备

只编写人员需求、固定验收和Harness接入，不编写product设置实现或调用DGX模型。

## 本次修改

- tasks/D04-desktop-settings.md：唯一应用入口、真实运行标记、窗口状态同步、设置面板、
  light/dark及blue/sunset、独立持久化、文件保留与本轮范围。
- harness/check_desktop_settings.py：先完整回归D01/D02/D03，再执行实际程序坞操作、
  真实遮挡核对、三应用文件链路、设置切换和刷新；读取计算样式确认外观真正变化，
  等待样式变化以兼容CSS过渡。保存交互、标记状态、样式、文件、截图与浏览器Trace。
  文件数据来自UI，fs仅只读核对；不把属性变化或本组验收当成官方视觉评分。
- harness/stages.py、harness/source_policy.py：注册desktop-settings和d04 Trace目录，
  初始优先HTML/样式/新设置源码，旧模块保留真实哈希可按需读，继续沿用防重复读取与token预检。
- tests/test_desktop_settings_stage.py：8项样式口径、属性伪通过阻断、背景URL限制、阶段路由、
  源码选择、旧回归门禁和只读核对完整性测试。
- docs/interfaces.md、README.md：同步接口与远程命令。
- dev-log/2026-12-18-terminal-calculator-finalized.md：记录D03人员验收发布的实际回传与统计口径。

本地103项离线测试通过；本轮真实DGX生成/浏览器验收待执行，未修改product或预填结果。
上传包排除product/.git/traces/模型/环境，不覆盖服务器正式成品和原始历史。
