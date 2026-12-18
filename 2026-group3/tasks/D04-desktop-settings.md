# D04：程序坞与可保存的外观设置

依赖正式product已通过D01/D02/D03，四应用notes/files/terminal/calculator已能协作。
只修改工作区product，需求/验收/Harness只读；增量集成，不重写已完成应用和文件系统。

## 程序坞

- 在已有底部taskbar内放置data-testid=dock容器，保持taskbar贴屏幕底部和窗口可用区域约定。
- 把现有四个app-launcher按钮移入dock，继续保留data-testid=app-launcher与各data-app-id。
  每个应用全页恰好一个启动按钮，不能另复制一套导致严格定位冲突。原窗口恢复入口保留。
- 点击按钮调用统一Desktop.windows打开、聚焦或恢复同一窗口，不创建重复实例，不切换成关闭。
- 每个按钮带data-window-state，值为closed/running/minimized，必须与真实窗口同步。
- 每个按钮内有dock-indicator元素，运行或最小化时可见（例如圆点），关闭时隐藏。
  状态变化要有实际可见标记，不能只改不可见属性；标题栏关闭/最小化也要更新状态。
- 复用现有窗口方法和事件；避免重复绑定或改坏拖动、缩放、贴靠、恢复和四应用联动。

## 设置面板

- settings-toggle为可见“设置”按钮，点击切换settings-panel面板显示/隐藏，开关不调用真实系统设置。
  每次页面载入时面板默认关闭，设置按钮保持可点击，不被应用窗口挡住。
- 面板含select控件theme-select（light/dark）与wallpaper-select（blue/sunset），标签用中文。
- 无旧配置时默认light/blue；已有合法配置要恢复，不能每次初始化覆盖。
- desktop根元素带data-theme与data-wallpaper，反映当前选择。
- 主题必须真正改变窗口/内容区的背景和文字颜色，保持表单、列表和终端可读；
  不能只改属性而不改外观，窗口几何与已有稳定控件保持兼容。
- blue/sunset使用两种明显不同的CSS纯色或渐变背景，作用于desktop根元素。
  本轮不使用图片URL、外网字体/素材或新构建依赖；不需要下载壁纸。
- theme/wallpaper保存到独立localStorage设置键，不clear整个storage、不破坏已有虚拟文件。
  刷新后属性、选择框和真实外观一致恢复；切换设置不能重置应用文件。
- 可采用独立settings.js、theme.css等小文件和HTML局部修改；不要重输整份大型HTML。

## 复用与上下文

Desktop.windows的open/close/focus/minimize/restore/snap/unsnap均已存在，
Desktop.fs的同步list/readFile/writeFile/mkdir/remove已实现；继续复用。
初始提供HTML、样式和新设置文件，已完成应用实现不默认预载但有真实哈希且可按需读。
当前文件清单在file_progress.files，完整版本源码在source_memory；不要循环读完整文件末行。

## 固定验收

先完整回归四应用和D01/D02，再在独立存储中实际操作：
逐一从dock打开/重复打开/最小化恢复/关闭，核对真实窗口、状态和可见运行标记；
两窗切换聚焦并验证遮挡；文件管理器建目录/文本、记事本编辑、终端读回；
切换light/dark、blue/sunset，读取真实计算后样式并截图；刷新后核对设置、文件与控件值；
再次用终端/记事本读文件、计算器计算，确认设置没有破坏功能。
写入数据来自真实用户交互，fs仅只读核对；保存交互、状态、样式、截图、虚拟文件与浏览器Trace。
本组固定验收不等同官方评分或人工视觉评分，不预先宣称整份期末作业完成。
