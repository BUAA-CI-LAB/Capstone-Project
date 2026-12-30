# D03第二部分：虚拟终端与计算器

基于已通过D03-files-notes的正式product增量开发。只写工作区product，需求/验收只读。
保留notes/files界面、同名保护与全部窗口功能，不重做文件系统或已完成应用。

## 公共接口与集成

- Desktop.windows提供open/close/focus/minimize/restore、snap/unsnap，复用同一窗口管理。
- Desktop.fs同步提供list/readFile/writeFile/mkdir/remove；list返回{name,path,type}数组，
  type为directory/file，readFile返回字符串。writeFile允许覆盖，父目录必须存在；
  mkdir重复报错，remove只删文件/空目录。错误throw Error，所有路径为规范绝对路径。
- terminal、calculator为新appId，各有单一app-window及app-launcher入口。
  复用window-titlebar/close/minimize/resize-handle、带appId的window-restore，
  保留window-snap-left/right/unsnap控件并复用已有贴靠。新窗口在屏内初始化，不改变notes/files的初始位置。
- 窗口DOM和控件放入初始HTML，以便DOMContentLoaded时已有通用事件绑定能够复用。
  不另外写相互冲突的窗口管理；新应用分别用小JS文件，避免输出整份旧HTML。
- 初始源码优先提供HTML、样式和本轮应用文件；稳定依赖保留真实哈希并可按需读取。
  实时文件列表在file_progress.files；完整当前源码在source_memory，不重复读取末行。

## 虚拟终端

仅运行网页虚拟文件命令，不运行真实Shell、任意JavaScript或网络请求。
控件均在terminal窗口内容区：

- terminal-input：input，单行命令。terminal-run按钮及Enter均可提交。
- terminal-cwd：文本元素，显示当前规范绝对目录，首次载入为/。
- terminal-output：历史输出区，追加用户命令与返回，适合演示；按纯文本显示。
- terminal-last-output：文本元素，单独保存最近一次命令返回，不含提示符或命令回显。
  cat的成功返回必须保留文件原文、多行与末尾换行；不要trim或当HTML渲染。
- terminal-status：非空可读反馈，data-state为ok/error/idle；失败为error，不能伪报成功。

至少支持help、pwd、ls [path]、cd path、mkdir path、touch path、cat path、rm path。
help列出这些命令；pwd返回当前绝对目录；ls每项一行，可给目录名加/。
所有文件命令调用同一Desktop.fs，路径参数支持绝对与相对路径；.、..在终端层解析为
规范绝对路径再交给fs，根的上级仍为根。首版无需管道、重定向、引号或含空格文件名。
cd只能进入已有目录；失败保持原cwd。缺失路径、未知命令、参数错误明确报错。
touch创建空文件，但已有文件必须保留原内容，目录同名则报错；rm不删除根或非空目录。
终端创建的文件能在文件管理器看到、记事本编辑；终端cat读到保存后的同一份内容。

## 计算器

calculator-expression为input；calculator-equals按钮与Enter都能计算，
calculator-clear按钮清空表达式，calculator-result文本区显示结果。
result带data-state：有效数值为ok，错误为error且文字非空，清空后为idle、内容空或0。
成功结果只显示数值，不加“结果：”前缀，便于读取；清空后表达式为空。

提供calculator-key按钮，data-value为0到9、.、+、-、*、/、(、)，点击追加表达式。
支持四则运算优先级、括号、小数和负数结果；除零、空表达式、非法输入报错。
只解析数学输入，不用eval或Function执行任意代码；错误后清空可正常继续计算。

## 固定验收

先完整回归D01/D02与files-notes，再在独立浏览器空间实际操作：
终端建目录和文件→记事本编辑→文件管理器看到→终端cat核对及touch保留正文→
错误命令与目录保护→刷新后重读→终端删除并在其他应用核对；计算器按键/表达式、
优先级、括号、小数、负结果、错误与恢复；两个新窗口拖动、缩放、最小化/恢复、关闭重开。
操作数据只能由真实UI生成，fs只读核对；保存调用/交互/错误、截图、虚拟文件产物与浏览器Trace。
本轮不做主题、壁纸、程序坞美化和官方评测，不将本组验收称为官方评分。
