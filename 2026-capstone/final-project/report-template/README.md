# 课程报告模板

期末大作业的课程报告分为小组报告与个人报告，模板基于 [ElegantPaper](https://github.com/ElegantLaTeX/ElegantPaper)。

| 文件 | 说明 |
| --- | --- |
| [group-report.tex](group-report.tex) | 小组报告，每组一份 |
| [individual-report.tex](individual-report.tex) | 个人报告，每位成员一份 |
| [group-report.pdf](group-report.pdf) | 小组报告模板的编译效果 |
| [individual-report.pdf](individual-report.pdf) | 个人报告模板的编译效果 |
| [elegantpaper.cls](elegantpaper.cls) | 模板文件，不需要修改 |
| [reference.bib](reference.bib) | 参考文献示例，按需替换 |
| [License](License) | ElegantPaper 的许可证（LPPL 1.3c） |
| [report-template.zip](report-template.zip) | 以上文件的压缩包，用于上传 Overleaf |

## 编译

使用 XeLaTeX 编译，参考文献使用 biber 处理：

```bash
xelatex group-report
biber group-report
xelatex group-report
xelatex group-report
```

在 Overleaf 上使用时，下载 `report-template.zip`，通过 New Project → Upload Project 上传，在 Menu 中把 Compiler 设为 XeLaTeX，Main document 选择要编写的报告。

## 撰写与提交

- 小组报告完整介绍项目，个人报告简要介绍项目整体，重点写本人负责的部分。两者的分工与贡献度需要一致。
- 报告中的数据需要能在 Trace、评测结果或开发日志中找到对应记录。
- 提交 PDF 与 LaTeX 源文件。小组报告命名为“组号-小组报告”，个人报告命名为“组号-学号-姓名-个人报告”。

[返回期末大作业说明](../README.md)
