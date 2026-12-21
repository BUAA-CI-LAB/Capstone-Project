# 跨设备 JSON 迁移
继承 restore。任务栏内添加可见按钮 data-testid=workspace-export 和可操作的文件选择 input type=file data-testid=workspace-import（允许按钮触发隐藏 input），错误时在页面可见 workspace-status 上设置 data-state=error 和非空提示。不要挡住旧控件。动态创建，建议分两次小修改分别实现导出与校验导入。离线运行。
点击导出立即调用 Desktop.workspace.capture() 获取当前状态，下载单个 UTF-8 .json，根对象为 {format:"StudyOS",version:1,fs,settings,todos,workspace}，全部用解析后的 JSON 值。fs 对应 desktop_fs_v1（默认 {version:1,nodes:{}}），settings 对应 desktop-settings（默认 {theme:"light",wallpaper:"blue"}，theme 为 light/dark，wallpaper 为 blue/sunset），todos 对应 studyos.todos 数组，workspace 对应 studyos.workspace。
导入先校验格式、版本、字段类型、合法绝对虚拟路径、节点类型、文本正文、待办字段、窗口白名单和有限数值。只接受正常数据，安全渲染，拒绝损坏文件。用原生 confirm 确认替换，取消保持原数据。只写上述四个键，写入前备份旧值，配额失败回滚，禁止 clear。成功自动刷新页面恢复；务必防止 pagehide 将旧窗口状态覆盖导入值（与恢复逻辑协调）。保留其他无关存储。验收将从一个浏览器实际下载，在另一个独立小视口导入，验证拒绝坏包、取消、文件正文、待办、主题壁纸、窗口及再次刷新。
只改工作区产品，保留原桌面与文本导入导出，使用稳定控件标识，执行 run_check。不要反复 ls。write_file 必须同时传 path 和 content；replace_text 必须同时传 path、expected_sha256、old、new。每次只写一小段，长文件分步局部追加。
另须导出和恢复 focusCount 非负整数，对应 studyos.focusCount，该键也加入上述白名单和回滚范围，保留累计专注次数。
