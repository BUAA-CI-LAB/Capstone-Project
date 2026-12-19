# Step22 AppWorld成功率优先方案

Step21基线与分页优化均为2/5。分页实验已经记录在报告资料中；本次新增独立accuracy配置，目标是改善复杂多步任务的执行可靠性。官方AppWorld开发说明要求训练和开发集用于开发及调参，固定测试集用于评估。先在与课程题号不重叠的两道dev任务验证通用方法，不查看固定题的详细评分条件，不为具体题目写入答案或操作步骤。

## 修改与条件

- 保留原baseline/optimized配置。accuracy增加持久执行记录（实际工具状态、观察编号、代码中的API及变量名），标注失败代码中的变量可能尚不存在；完整记录存在独立Trace。
- 增加`search_observations`和`remember_progress`工具，允许模型按关键词取真实历史结果、保存阶段进度及证据引用。保留状态化官方Python会话。上下文超限时逐步缩短最近历史和显示的执行记录，完整观察仍可通过编号读取。
- 对阶段规划、出错后查阅相关文档、部分执行失败后确认已有状态、分页完整性及最后验证提供通用提示。所有模型动作仍使用原安全边界与官方环境。
- 本次新配置使用48次模型请求、72次工具、3600秒任务总预算；原单轮2048输出token、600秒请求等待、温度0、相同27B FP8服务。查看得分时同时记录额外计算成本。该实验是组合改进与预算变化，不与原分页实验混淆。

## 运行命令

上传`final-project-desktop-step22.zip`至家目录。用户已有AppWorld环境和数据，因此无需再次安装或下载。

```bash
cd ~
unzip -o final-project-desktop-step22.zip -d ~
source ~/venvs/vllm/bin/activate
cd ~/final-project-desktop
python -m unittest discover -s tests -q
deactivate
source ~/venvs/appworld-capstone/bin/activate
export AW_ROOT="$HOME/appworld-capstone"
```

预期167项测试OK。先在开发子集运行，固定选取官方dev列表前两道不属于课程的任务，自动注册`capstone_group3_dev2`。

```bash
mkdir -p traces/console
set -o pipefail
python -m harness.eval_appworld \
  --root "$AW_ROOT" --label appworld-accuracy-dev-r1 \
  --profile accuracy --dataset dev --dev-count 2 \
  --max-calls 48 --max-tools 72 --max-seconds 3600 \
  2>&1 | tee "traces/console/appworld-accuracy-dev-r1-$(date -u +%Y%m%d-%H%M%S).log"
appworld evaluate appworld-accuracy-dev-r1 capstone_group3_dev2 --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" \
  --label appworld-accuracy-dev-r1 --output runs/appworld-accuracy-dev-r1-export
```

开发任务用于检查通用执行流程及资源消耗，其得分不计入课程十题。若需调试，只在dev资料上做迭代；实际课程题的隐藏条件及详细判定内容不用于调参。开发验证完成后冻结同一配置，整批正式复测：

```bash
python -m harness.eval_appworld \
  --root "$AW_ROOT" --label appworld-accuracy-r1 \
  --profile accuracy --dataset course \
  --max-calls 48 --max-tools 72 --max-seconds 3600 \
  2>&1 | tee "traces/console/appworld-accuracy-r1-$(date -u +%Y%m%d-%H%M%S).log"
appworld evaluate appworld-accuracy-r1 capstone_group3_fixed --root "$AW_ROOT"
python -m evaluation.export_appworld --root "$AW_ROOT" \
  --label appworld-accuracy-r1 --output runs/appworld-accuracy-r1-export
tar -czf appworld-accuracy-r1-results.tar.gz \
  runs/appworld-accuracy-dev-r1-export runs/appworld-accuracy-r1-export
```

已存在的实验标签不得重用。官方评分以实测为准，不能预填5/5。完整原始运行Trace和数据库仍保留在DGX，回传使用导出后的得分和运行元数据。若开发验证存在执行问题，保留记录再处理；不要把测试题得分当调参反馈。

本地167项测试通过，新增3项覆盖源事实与索引、历史窗口裁剪后的持久记录、开发子集排除课程任务。真实开发和正式评测仍未运行。
