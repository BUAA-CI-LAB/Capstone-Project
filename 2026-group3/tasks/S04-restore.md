# 自动恢复工作区
继承 todos。新增独立初始化，建议在 ui-menu.js 末尾追加或另用 session.js 并引用。现有 app.js 在 DOMContentLoaded 设初始位置，请在它之后恢复。所有应用均在 [data-testid=app-window]，data-app-id 为 notes/files/terminal/calculator。以 Desktop.windows.open(id)、snap(id,side)、minimize(id)、focus(id) 恢复。关闭窗口有 hidden 类，最小化有 minimized 类，贴靠有 data-snap-side=left/right。任务栏 data-testid=taskbar。
暴露同步 Desktop.workspace.capture()，返回当前状态对象 {windows:[{id,x,y,width,height,side,minimized}],notePath}。仅记录打开或最小化的窗口，按层级从低到高；普通窗保存像素几何，贴靠用 side，新视口重新贴靠。普通窗限制在可用区，最小320×200。notePath 为已保存的绝对路径或空串。pagehide 时同步存入 localStorage 键 studyos.workspace；页面重新打开或刷新自动恢复。已保存的笔记通过 Desktop.fs.readFile(path) 读回，填入 #notes-path 和 #notes-editor；失效路径安全跳过。窗口正常关闭后刷新保持关闭。无数据时默认全关。保留待办、文件、设置。恢复只涉及已保存内容。
验收会打开并移动缩放文件窗口、保存中文笔记并贴靠、最小化计算器，再刷新核对窗口几何、状态和笔记正文。
只改工作区产品，保留原桌面与文本导入导出，使用稳定控件标识，执行 run_check。不要反复 ls。write_file 必须同时传 path 和 content；replace_text 必须同时传 path、expected_sha256、old、new。每次只写一小段，长文件分步局部追加。

本轮上下文有限，已提供 ui-menu.js、windows.js 和 snap.js。优先直接用 replace_text 在已加载的 ui-menu.js 末尾追加独立的工作区初始化逻辑，使用末尾唯一上下文和当前哈希。避免读取整份 HTML 和其他业务脚本。需要确认某个标记才使用 run_shell 的 grep -n 局部查询。利用现有公开接口，DOMContentLoaded 后恢复。恢复前先确认 studyos.workspace 有数据。每次小范围修改后及时 run_check。
