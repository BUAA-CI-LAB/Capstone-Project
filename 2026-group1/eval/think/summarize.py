"""Aggregate numerical counts only, never export messages or task data."""
from pathlib import Path
import sys,json,hashlib,zipfile
tag=sys.argv[1]
base=Path('private')/tag
run=base/(tag+'-bf16')
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
ids=read('official-task-ids.json')
old=read('previous.json')
allrows=[]
for tid in ids['odysseybench']+ids['appworld']:
    f=run/'traces'/tid.replace('/','_')/'agent.jsonl'
    if not f.exists():continue
    rows=lines(f)
    calls=[r for r in rows if r['type']=='llm']
    ok=[r for r in calls if r.get('usage')]
    for r in ok:
        cfg=r['input']
        assert cfg['chat_template_kwargs']==dict(enable_thinking=True,reasoning_effort='xhigh')
        assert cfg['max_tokens']+r['usage']['prompt_tokens']==32768
    counts=[r['usage'].get('completion_tokens_details',{}).get('reasoning_tokens',0) for r in ok]
    record=dict(task=tid,state=rows[-1].get('status','running'),calls=len(calls),reasoning_tokens=sum(counts),with_reasoning=sum(c>0 for c in counts),max_input=max([r['usage']['prompt_tokens'] for r in ok] or [0]),generated=sum(r['usage']['completion_tokens'] for r in ok),seconds=round(rows[-1].get('duration_s',0),1))
    allrows.append(record)
    print(tid,record['state'],len(calls),record['reasoning_tokens'],record['generated'],record['max_input'])
if len(sys.argv)>2:sys.exit()
assert len(allrows)==10 and all(r['state']!='running' for r in allrows)
scores=read(run/'official.json')
m=read(tag+'.metrics.json')['summary']
assert 'bf16 verified '+str(sum(scores.values()))+' 10' in Path(tag+'.verify').read_text()
assert len(lines(Path(tag+'.replay.jsonl')))==10
def label(x):return '通过' if x else '未通过'
def total(k):return sum(r[k] for r in allrows)
titles=['项目活动汇总','成交统计','发票整理','日历时长','成绩写回','转账统计','运动计划','文件整理','歌单','邀请处理']
report=f"""# Qwen3.8-27B BF16 · xhigh 全套复测

本轮 {sum(scores.values())}/10，上轮关闭思考 {sum(old.values())}/10。两次使用同一常驻服务配置。除开启最高思考档外，本轮还扩大历史窗口、输出预算和超时上限，因此结果差异不能单独归因于思考模式。

|任务|不开启思考|xhigh|轮数|推理 token|总生成 token|秒|
|---|---|---|---:|---:|---:|---:|
"""
for title,r in zip(titles,allrows):
    tid=r['task']
    report+=f"|{title} {tid}|{label(old[tid])}|{label(scores[tid])}|{r['calls']}|{r['reasoning_tokens']}|{r['generated']}|{r['seconds']}|\n"
report+=f"""
共 {total('calls')} 次正式请求，{total('with_reasoning')} 次记录到正数推理 token。输入峰值 {max(r['max_input'] for r in allrows)}，总推理 {total('reasoning_tokens')}，总生成 {total('generated')}，累计任务耗时 {total('seconds')/60:.1f} 分钟。每次输入与生成上限合计 32768，模型可提前结束。单独预检不计入得分或指标。

服务使用 5 GiB KV 缓存、单并发、eager 模式、前缀缓存。TTFT P50/P95 为 {m['median_ttft_ms']} / {m['p95_ttft_ms']} ms，TPOT P50/P95 为 {m['median_tpot_ms']} / {m['p95_tpot_ms']} ms。生成 token 总数除以请求耗时之和为 {m['output_tokens_per_request_second']} token/s。采样峰值 {m['sampled_engine_peak_MiB']/1024:.2f} GiB，前缀缓存命中率 {m['prefix_hit_rate']:.2%}。

判分已复核，回放检查使用已记录的工具返回值。原始记录保留于 Spark 的 ~/cobza-final-2026/xhigh-1222/private/{tag}/{tag}-bf16/。不公开原始推理文本或 AppWorld 解密数据。
"""
save(tag+'.counts.json',allrows)
Path(tag+'.md').write_text(report)
sources=read(base/'sources.json')
for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
with zipfile.ZipFile(tag+'.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    files=set(sources)|{'batch.sh','smoke.sh','README.md','tests.log','previous.json','summarize.py','serving/watch.py'}|set(map(str,Path('tools').glob('*.py')))
    for f in sorted(files):z.write(f)
    for p in [base/'sources.json',base/'course.json',run/'official.json']+[Path(tag+s) for s in ['.metrics.json','.counts.json','.replay.jsonl','.md']]:z.write(p,'evidence/'+p.name)
