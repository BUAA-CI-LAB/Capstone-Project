# S03-C PDF 和图片资料

继承 file-text。继续使用原 files-upload、files-download、files-list 拖放与 files-status，保持文本及 D01–D04、ui-shell、移动功能。纯前端 file:// 离线。只做资料存取，阅读器留到下一步。

1. 在 fs.js 增加二进制资料节点（type 为 binary，含稳定 ID、原名、MIME、字节数），在同一套目录中 list、move、remove。可在 fs.js 内或新建 documents.js 实现 Desktop.documents 和 IndexedDB Blob 读写；若新文件需正确引用。localStorage 仅存元数据。原 readFile、writeFile 拒绝二进制，终端 cat 和记事本不得破坏原件。移动时保持 ID，删除后回收对应 Blob。
2. 扩展 files.js 导入下载。支持 PDF、PNG、JPEG，20 MiB 上限。重名和错误处理沿用文本阶段，先成功存 Blob 再提交目录节点，失败回滚，错误可见。选中后 files-download 下载原始字节，文件名使用当前名称。双击二进制给出下载提示，避免当文本打开。操作完成后再给出 ok。重载后仍可列出、移动、改名、下载和删除。
3. 验收将选择 PDF、拖放 PNG、检查 IndexedDB 中存在实际 Blob、拒绝重复和超限、刷新后比对下载文件名与 SHA256、改名移动和删除。保留早期阶段的所有检查。

优先增量替换。write_file 只用 path、content；replace_text 必须传 path、expected_sha256、old、new。分小步写入后 run_check。
