# D01首次小测：一个可打开、拖动、关闭和重开的窗口

这只是D01子任务，不是完整D01验收。完整D01仍要求多窗口、置顶、缩放、最小化与贴靠等。

由本地模型生成workspace/product/index.html及所需本地CSS/JS。浏览器直接打开，无后端、构建、外网素材。
界面简洁可读，有桌面、一个“记事本”启动按钮以及一个带标题栏和关闭按钮的窗口。
此阶段记事本仅占位，不实现文本编辑和文件保存。

## 测试定位约定（必须精确匹配）

- 桌面根元素：data-testid="desktop"。
- 启动按钮：data-testid="app-launcher"，data-app-id="notes"。
- 窗口根元素：data-testid="app-window"，data-app-id="notes"。
- 窗口内标题栏：data-testid="window-titlebar"，关闭按钮：data-testid="window-close"。
- 初始窗口隐藏；单击启动按钮后可见。再次启动仍只有一个记事本窗口。
- 标题栏左侧可拖动；初次位置建议x=150、y=120，宽约480、高约300，留出拖动空间。
- 鼠标拖动120px水平、70px垂直后，窗口实际坐标应改变至少30px，且标题栏仍可操作。
- 关闭后不可见，再点击启动按钮可正常重开。
- 无未处理JavaScript异常。不能改验收脚本，不能根据测试环境绕过真实功能。

## Agent完成流程

先简短规划，再自主调用list_files/read_file/write_file编写产物，调用run_check执行固定浏览器验收。
根据真实错误修复，直到验收通过或预算终止。仅在write_file的content参数中提交真实完整文件内容，
不要包Markdown代码围栏。路径相对工作区product，例如index.html、styles.css、app.js。
全部源码、调用、失败与截图由Harness保存，不把模型自述作为验收结论。
