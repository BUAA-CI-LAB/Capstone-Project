# Step15第二次运行：重名创建覆盖原文的定位与续修准备

## 材料与来源验证

组员提供d03-files-notes-debug.tar.gz，20,874,572字节，SHA256：
19b0d110add80d4dda989a46aefb9c4b0f28672ede9c8309f2f7b362dfdfc13a。
完整gzip校验通过，检查路径/类型后解包411项到独立review目录，不修改原包。
原始数据包含072215与074400两轮Trace、源码与截图；原始浏览器zip按打包命令排除。
续修来源链、初始快照、实际写入历史与最终工作区哈希验证通过；检查器源码与本地固定版本相同。
审核结果另存outputs/d03-files-notes-review-20261218/verification-result.json。

## 实际结果与根因

运行20261218T074400431456Z-3164bbbc新增notes.js；check-002已通过：
旧D01/D02回归、文件管理器控件、UI创建目录/文件、双击后编辑保存、关闭重开、
另存新路径后文件管理器刷新可见。

下一项在重名创建会议.txt时失败：files-status实际为data-state=ok，显示“已创建 会议.txt”，
而需求要求报错且保留原内容。files.js的createItem只验证名称格式，然后直接调用
fs.writeFile(target, '')，没有先检查当前目录是否已有同名项。
底层writeFile按D02契约允许覆盖文本；该调用会将已有文件正文改为空字符串。
不能修改底层覆盖语义，否则记事本正常保存与D02验收会退化；应由新建操作做重名保护。

原fs.js在独立内存storage的接口探针确认：先写正文再写空串会变为空串，正常覆盖并重载
仍能读到新正文。这是数据API探针，不是浏览器UI复测，未修改product实现。

原运行13次模型请求、19次工具、117825累计token、耗时208.571734秒，最后因重复读取
styles.css第145行触发保护；未通过，不发布。最终模型请求实际已有styles.css完整1—145行
以及真实重名错误，不能归咎于该错误没有传给模型。

## 本次修改

- harness/coding_tools.py：仅files-notes阶段让read_file的path枚举限于尚未完整提供的文件，
  拒绝模型重复读取已在source_memory中的完整当前版本；按需读取依赖仍可用，版本变化后重开。
  复制工具声明后再修改enum，不污染其他阶段或全局schema；程序真实分页读取仍记录origin=harness。
- tasks/D03-files-notes.md：说明当前源码与可读文件枚举的关系。
- tests/test_files_notes_stage.py：新增3项，覆盖枚举隔离、重复读取拒绝/版本失效，以及分页/程序读取兼容。
- README.md：给出精确来源的预检与续修命令，人员提示聚焦createItem重名保护，保留notes.js。

本地87项离线测试通过；未修改任何product源码或放宽验收，未代替DGX模型完成修复。
本轮人员定位提示将保存在repair-note中，远程修改与真实UI验收仍待运行。
