# Step25 AppWorld 最后一轮优化

开发集失败任务的脱敏调用记录显示 16 次工具异常，其中 8 次认证错误、3 次参数校验错误、3 次不存在的 API、2 次不支持的导入。多次登录及 API 探索占用了调用预算。

documented 模式从官方环境已经提供的公开 API 列表生成目录，允许模型查询真实接口名，自动保留已经查阅的文档观察编号，并根据实际认证及参数错误提供修复提示。模型使用持久变量保存各应用的登录结果和令牌，查阅真实接口定义再执行。沿用防重复、提交复核、截断恢复。每题模型请求上限增加到 64 次，工具尝试上限 96 次，任务时间上限仍为 3600 秒，单轮输出 2048 token。比较时记录预算改变及实际开销。

## 运行

上传 final-project-desktop-step25.zip 至家目录，终端 A 保持本组原有服务。终端 B 建议使用 tmux。

```bash
cd ~
unzip -o final-project-desktop-step25.zip -d ~
source ~/venvs/appworld-capstone/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -p 'test_appworld.py' -q
curl -fsS --max-time 10 http://127.0.0.1:8103/v1/models
python -m evaluation.run_guarded dev --profile documented
```

检查开发集评分和运行状态后，使用同一代码及配置完整评测课程五题。

```bash
python -m evaluation.run_guarded course --profile documented
```

两个入口均自动运行、官方评分、脱敏导出和打包。回传项目目录中的 appworld-documented-dev-r1-results.tar.gz 与 appworld-documented-r1-results.tar.gz。保留历次完整评测，采用独立运行的官方成绩。模型能力和新增预算的贡献无法用单轮实验分别确定。

本地 187 项测试通过。DGX 实测待完成。
