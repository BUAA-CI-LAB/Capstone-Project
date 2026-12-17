# 第六步准备：进度摘要与双窗口

依据：首次D01-smoke已开发通过，复验通过；第一轮出现4次验收前重复改写，约511.76秒。
本轮不预先生成主任务产物，准备下一阶段Harness、人员需求和固定验收。

## 改动

- harness/coding_tools.py：真实文件SHA256、本次每文件写入次数、最近6次工具结果和检查次数，
  作为工具对象持有的事实摘要，不随模型历史裁剪丢失；写入或文件存在不算功能完成。
  验收模块只能由smoke/two-windows白名单选择，模型仍只看到无参数run_check。
- harness/run_d01.py：增加--stage smoke/two-windows，默认保持smoke兼容；
  分别加载需求、选择验收和保存Trace；新增initial-product-hashes.json，记录继承的成品。
  提示模型先读已有文件，写好后先检查，再依据错误修复。等待/输出预算保持step05默认值。
- harness/check_two_windows.py：只读双窗口验收，真实UI打开、重复启动、暴露标题栏点击、
  双向置顶、两窗拖动、独立关闭、重新打开及统一API存在性。
  置顶同时比较数值z-index和交叠区域elementFromPoint命中的前方窗口，不能只用颜色或自述。
  固定1280×800视口，网络请求阻断；保留截图、浏览器Trace、断言、异常和退出码。
- tasks/D01-two-windows.md：notes/files双窗口契约、坐标建议和增量开发要求。
- tests/test_d01_progress.py：新增历史裁剪后事实保留、已有文件不冒充本次写入、
  固定验收模块路由、交叠区域计算、阶段任务选择及失败不发布测试。
- README、docs/interfaces.md、tasks/D01-windows.md：同步阶段范围与运行说明。

双窗口开发不等于完整D01；缩放、最小化与恢复、贴靠尚未加入本阶段。
只改准备代码和文档，未修改正式product，也未将回传产物混入更新包。
本地没有安装Python Playwright，本轮运行23项离线测试全部通过，
新浏览器验收尚待DGX实际运行验证；不能将离线mock测试当成网页验收通过。

## 远程运行

上传step06更新包，在家目录unzip -o，保留.git、旧Trace、服务日志和product。
测试通过、8103接口正常后，在group3-development tmux会话只启动一次two-windows。
成功需summary.task=D01-two-windows、status=passed、acceptance_passed=true，
并人工看双窗口截图、源码与真实遮挡。模型自述和窗口接口存在性不能替代用户操作检查。
若失败，保存Trace与工作区；正式product仍为上次成功版本，不盲目重复跑或清理。

进度提示能否减少重复改写尚待验证；阶段任务已变化，不可与旧smoke直接做性能提升百分比比较。
