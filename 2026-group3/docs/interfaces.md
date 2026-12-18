# 初版模块接口约定

以下是人员制定的需求接口，不含桌面实现代码。实际变更要同步修改依赖模块的需求和验收，
记录原因和版本，避免不同应用各自保存互不相通的数据。

## 运行和依赖

- 主入口为product/index.html；HTML/CSS/JS可拆文件，以浏览器直接打开运行。
- 首版不依赖后端、外网素材、CDN或构建步骤。
- 自动化检查保持一致的浏览器、打开方式与存储环境；跨刷新在同一测试环境中验证。
- 测试使用独立浏览器存储空间，不清理用户日常浏览器数据。

## 窗口管理（D01）

对应用提供统一的open、close、focus、minimize、restore接口，具体入口归于window.Desktop.windows。
窗口按appId区分，状态包括窗口ID、位置、尺寸、层级、是否最小化。
首版同一应用使用单窗口，重复启动恢复并聚焦已有窗口。
拖动、缩放、贴靠由窗口管理统一提供，应用复用，不能各自重复实现。
双窗口阶段使用notes、files两个appId，内容暂占位；先提供open/close/focus函数，
window-controls阶段增加minimize/restore和右下角缩放手柄，贴靠留待后续阶段。
缩放最小宽320、高200；恢复保留位置尺寸并聚焦，桌面恢复入口用window-restore及对应appId标记。
窗口根元素的数值z-index代表前后层级，
聚焦必须改变实际遮挡关系。稳定控件约定见tasks/D01-two-windows.md。
window-snap阶段补充snap(appId, side)、unsnap(appId)，side为left/right；
贴靠占据扣除底部任务区后的左右半区，退出贴靠恢复原位置尺寸。
控件为window-snap-left、window-snap-right、window-unsnap；正常窗口拖动限制在可用区域。

## 虚拟文件系统（D02）

统一入口为window.Desktop.fs，提供list、readFile、writeFile、mkdir、remove。
路径为绝对虚拟路径，以/为根，目录与文本文件类型可区分。
所有应用必须共享同一份数据；重复名称、路径不存在、把目录当文件等情况返回明确错误。
不得删除根目录；非空目录删除行为首版明确报错，不隐式递归删除。
文件和目录写入localStorage并在刷新后恢复，保留可扩展的数据版本号。
这里只操作网页虚拟文件，不操作个人电脑真实文件或服务器文件。

D02首版为同步接口；list返回直接子项数组{name,path,type}，type为directory/file，
readFile返回字符串。writeFile创建或覆盖文本，mkdir同名报错，父目录均须存在；
所有失败throw带非空message的Error且保持原数据。仅接受规范绝对路径（无.、..、
空段、反斜杠或非根尾斜杠），localStorage独立键中的JSON带整数version>=1。
详细需求与接口验收范围见tasks/D02-filesystem.md；本轮不把API测试当作应用UI测试。

## 应用与设置

D03第一部分的真实UI控件、双击联动及错误语义见tasks/D03-files-notes.md。
files/notes保留D01窗口根与标题栏；内容区通过共享fs读写。新建同名文件不得覆盖，
记事本显式保存则允许覆盖；接口验收与真实UI验收分别保留。

- 文件管理器、记事本、终端访问Desktop.fs，不维护独立文件副本。
- 终端首版仅支持help、pwd、ls、cd、mkdir、touch、cat、rm等明确命令，
  不执行真实Shell、任意JavaScript或服务器命令。
- 计算器支持加减乘除和清空，对无效输入给出明确反馈。
- terminal/calculator的控件与命令语义见tasks/D03-terminal-calculator.md；
  touch已有文件保留正文，cat按纯文本保留换行，数学输入只能由受限解析器处理。
- 程序坞使用统一应用入口；深色模式、壁纸选择可保存并恢复。
- D04程序坞保留每应用唯一app-launcher；data-window-state为closed/running/minimized，
  dock-indicator显示运行标记。设置面板theme-select/wallpaper-select选择light/dark与blue/sunset，
  desktop根的data-theme/data-wallpaper与真实样式、持久化一致；详见tasks/D04-desktop-settings.md。

## 可测试接口

- 核心控件提供稳定data-testid，建议包括desktop、dock、app-window、window-titlebar、
  window-minimize、window-close、window-resize-handle；应用元素再按应用名前缀命名。
- 不把截图视觉判断作为唯一验收；检查坐标、状态、文件内容及持久化行为。
- 不通过测试接口直接篡改数据来代替真实UI操作。接口测试与用户操作测试分别记录。
