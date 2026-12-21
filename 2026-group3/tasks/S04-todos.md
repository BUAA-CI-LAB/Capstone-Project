# 待办组件
在已发布 file-text 桌面上开发，离线直接打开。仅新增任务组件。已提供 ui-menu.js；建议在其末尾追加独立初始化逻辑，或在 index.html 的 ui-menu.js 后引用小文件 todo.js。用 DOM 动态创建，低层级挂在 [data-testid=desktop] 内右上方，避免遮住窗口或任务栏。窗口都关闭时可操作。只用本地资源，样式简洁可读。所有控件标识均为 data-testid。
原生文本框 todo-title，日期 input type=date 的 todo-date，按钮 todo-add。拒绝空白标题。新增后列表每项 todo-item 显示原文与 YYYY-MM-DD 日期，内部复选框 todo-done 和删除按钮 todo-delete。用 textContent 安全渲染。支持多项、切换完成与删除、刷新保留。localStorage 键 studyos.todos 的值为 JSON 数组，每条含唯一字符串 id、title 字符串、date 字符串（可空）、done 布尔。保留旧文件与设置。验收通过真实点击创建两项、完成、刷新、删除。
只改工作区产品，保留原桌面与文本导入导出，使用稳定控件标识，执行 run_check。不要反复 ls。write_file 必须同时传 path 和 content；replace_text 必须同时传 path、expected_sha256、old、new。每次只写一小段，长文件分步局部追加。
