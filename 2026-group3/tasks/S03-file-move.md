# S03-A 文件及目录移动与改名

从已发布的 StudyOS 桌面增量开发。已有 fs.js 和 files.js 在 source_memory。保持 D01–D04 与 ui-shell，离线直接打开 index.html。只做文件管理功能。优先在 files.js 的 init 动态添加原生控件到 .files-toolbar，可换行。避免重写 HTML。所有新控件的标识均指 data-testid。保留原控件、列表和选择行为。

1. 在 fs.js 扩展同步 Desktop.fs.move(source, destination)，两参数均为完整绝对路径。沿用已有路径校验。源须存在，目标父目录须存在且为目录，禁止移动根、同名覆盖、移入自身或子孙。文件、非空目录和全部后代一次性更新路径，保留节点全部属性。同前缀不同目录不受影响。在内存验证后单次保存，失败抛出明确错误且保留原数据。
2. 在 files.js 内增加 files-rename 按钮，使用原 files-name 输入新单个名称。增加 files-destination 文本框输入已存在的目标目录绝对路径、files-move 按钮。点击 files-item 选中后点击相应按钮，调用 move。操作后留在原目录、刷新列表、清除失效选择。错误反馈到 files-status 的 data-state=error 和非空文字，成功 ok。保留原有记事本、终端及设置联动。移动已打开笔记时同步对应路径。
3. 验收会从界面创建含中文的目录和文件、重名失败、重命名、跨目录移动、拒绝循环、移动含文件的目录，刷新后核对正文。新功能和旧功能都须可点击。

工具 write_file 仅传 path、content；replace_text 必须提供 path、expected_sha256、old、new。优先局部替换，修改后 run_check，依据实际失败迭代。
