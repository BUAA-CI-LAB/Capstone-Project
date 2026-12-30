# S03-B 本地文本导入导出

继承已通过 file-move 的产品，保留移动改名及旧应用。files.js 和 fs.js 已预载，优先在 files.js 内增量添加控件和逻辑，避免重写 HTML。离线直接打开。控件标识均指 data-testid。

在文件管理器 .files-toolbar 增加原生 input type=file（files-upload，单文件，入口可操作）和下载按钮 files-download。files-list 接受用户拖放文件，与选择文件共用导入流程。明确提示可以拖放。阻止浏览器默认打开拖入的文件。

导入当前虚拟目录，支持 UTF-8 txt、md（扩展名忽略大小写），保留换行和原文。拒绝非法名称、损坏编码、同名文件或目录、超过20 MiB、未知类型及存储失败；不得覆盖已有内容。异步读完再复核同名，成功调用 Desktop.fs.writeFile 并更新列表。重置选择器以便重复选择。反馈到 files-status 的 data-state=ok 或 error，错误须有说明。双击在记事本打开并可保存。选中后点击下载，通过浏览器 Blob 下载实际最新文本，保持原文件名；目录或未选中报错。

验收含中文文本、重复导入、拖放 Markdown、刷新、编辑再下载、非法扩展名。后续阶段再接入二进制。write_file 只用 path、content；replace_text 使用 path、expected_sha256、old、new。局部修改后 run_check。
