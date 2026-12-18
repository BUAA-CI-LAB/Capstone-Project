# D03第一部分：文件管理器与记事本联动

基于已通过D01、D02的正式product增量开发。只写product，任务/验收/Harness只读。
本轮不做终端、计算器和桌面美化，不重新生成已完成模块。

## 复用已有接口

- window.Desktop.windows：open/close/focus/minimize/restore，snap(appId, side)/unsnap；
  notes、files为单窗口。保留现有标题栏、全部窗口控件、尺寸/位置和data-testid。
- window.Desktop.fs：同步list/readFile/writeFile/mkdir/remove。
  list(path)返回直接子项数组{name,path,type}，type为file或directory；readFile返回字符串。
  mkdir重复时报错；writeFile创建或覆盖文本；父目录必须存在；remove只删文件或空目录。
  失败throw带message的Error。路径为规范绝对路径；底层负责localStorage持久化。
- 不给这两个应用再建独立持久化副本，不重置Desktop命名空间，不更改已通过的fs实现。

Harness优先提供index.html、样式和新应用源码；稳定窗口/文件系统库列在真实文件清单中，
如有必要可用read_file读取。优先通过以上接口集成，不循环读取或重写稳定依赖。
程序每轮file_progress.files已给出完整实时文件名与哈希，本阶段不提供重复list_files入口。
read_file的path枚举仅列尚未完整提供的文件；已在source_memory中的完整当前源码直接使用，
不要反复读取末行。文件实际版本变化后，缺失的当前版本会重新开放读取。
推荐两个应用各用独立小JS文件，HTML做局部修改，按需加应用样式，单次输出避免过长。

## 文件管理器（现有files窗口内容区）

初始目录/；提供下面这些可见且可实际点击/输入的控件：

- files-path：input，展示当前完整目录路径，允许输入路径。
- files-go：按钮，跳转files-path指定目录；files-parent：按钮，返回上级，根仍为根。
- files-name：input，输入待创建名称（只接受单个非空文件名/目录名，无斜杠、反斜杠、.或..）。
- files-new-directory / files-new-file：按钮，在当前目录创建目录/空文本文件。
  创建同名项必须报错并保留原内容，不调用writeFile覆盖现有文件；创建后刷新列表。
- files-refresh：按钮，重新从共享fs读取当前目录。
- 每个直接子项为files-item元素，data-name为原始名称，data-type为file/directory；
  可点击选中，双击目录进入，双击文本文件调用共享fs读入记事本并打开/聚焦notes窗口。
- files-delete：按钮，删除已选中项；非空目录删除报错，不做递归删除。
- files-status：可见状态区，操作失败时显示非空错误文字；不使用alert/prompt/confirm弹窗。
  状态区带data-state，失败为error，成功为ok，未操作可为idle。

列举和创建/删除操作均走共享fs；用户文本用textContent等安全方式显示。
操作后更新当前目录、选中项与列表，不显示已删除文件的缓存副本。

## 记事本（现有notes窗口内容区）

- notes-path：input，当前完整文件路径，可以修改为其他路径。
- notes-editor：textarea，编辑完整文本，支持中文、多行和空文本。
- notes-open：按钮，从notes-path调用fs.readFile，失败显示明确错误，不假装打开缓存内容。
- notes-save：按钮，将当前文本写到notes-path；成功反馈、失败显示错误，不能虚报保存成功。
- notes-status：可见状态区，操作失败时显示非空错误文字。
  状态区同样用data-state=error/ok/idle区分结果。
- 从文件管理器双击打开时填入路径和真实文件内容；不得只显示文件名或占位文本。
- 保存到同一目录的新文件路径后，文件管理器点刷新能看见；重开文件可读回实际保存内容。

## 布局与本轮验收

工具栏可换行，列表/编辑区在窗口内部滚动，适配原480x300窗口和320x200最小尺寸；
不要让新内容把窗口撑大或覆盖标题栏控件。控件用中文可读标签，保留现有启动入口。

先回归完整D01+D02；再在独立浏览器空间用真实点击/输入完成：
创建嵌套目录和文本文件→双击编辑保存→关闭重开→另存为新路径→刷新文件列表→
重复创建/非法名称/非空目录删除的错误反馈→刷新页面重开读取→删除并验证记事本打开报错。
测试同时从公开fs读取作为独立内容核对，但不通过fs写入来代替UI创建或保存。
保留交互记录、真实文件读取、截图、浏览器Trace、刷新前后虚拟文件产物和错误位置。
本阶段通过不代表终端、计算器或完整桌面已完成。
