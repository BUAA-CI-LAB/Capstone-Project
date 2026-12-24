"""Group 2: filesystem-based Odyssey Lite adapter. No access to evaluator inputs."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval.memory_rag import KeywordChunkMemory, MEMORY_TOOL_SCHEMA
from harness.tools import _schema
from harness.context import compact_messages, truncate_text
from harness.llm_client import OpenAIStreamClient
from harness.tracer import TraceLogger, now_iso, real_monotonic

SYSTEM = """You are a local office coding agent. Complete the current user's intent using the provided historical dialogue as memory and the actual input files. Decode specific requirements from relevant user messages (including names, formats, destinations, units and layout). History may contain unrelated requests, proposed or stale values: only perform the current intent. Follow explicit requirements exactly. The current files are authoritative for data. Plan briefly, inspect the real inputs, execute, then reopen and verify the saved work. Correct mistakes before stopping.
Tools: execute_python runs fresh Python each call, with openpyxl, python-docx (import docx), pypdf, icalendar and standard library. No pandas, shell, internet or external mail. Only files persist. Use concise code and print short evidence. The current directory IS testbed. Use relative paths data/ for all office files, calendar/<name>.ics for calendars, emails/<recipient name>/<subject>.eml for simulated mail. Never access parent paths. Do not create scripts on disk. For mail use email.message.EmailMessage with From, To, Subject and text body. Include any requested attachments. Save under the recipient's name, create folders as needed. Word reports must include all key information in body paragraphs, even when using tables. Excel outputs are read from the active worksheet. Respect exact filenames, existing formats, and user-specified text. Preserve unrelated data.
After checking the actual artifacts, end with a short factual final message without tool calls. If stuck report the specific issue. Never claim actions you did not execute."""
TOOLS = [_schema("execute_python", "Run Python in testbed and return stdout, errors and changed files. Supply standalone code.",
                 {"code":{"type":"string"}},["code"]), MEMORY_TOOL_SCHEMA]

def history_text(raw):
    rows=[]
    for block in raw:
        for name,session in block["conversation"].items():
            if not isinstance(session,list):
                continue
            rows.append("["+str(block["conversation"].get(name+"_date_time",name))+"]")
            for line in session:
                rows.append(f"{line['speaker']}: {line['text']}")
    return rows

def inventory(d):
    result={}
    for p in d.rglob("*"):
        if p.is_symlink():
            raise ValueError("Unexpected symlink")
        if p.is_file():
            result[p.relative_to(d).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return result

def execute(d,code):
    before=inventory(d)
    with tempfile.TemporaryFile() as stream:
        try:
            ret=subprocess.run([sys.executable,"-I","-B",str(Path(__file__).with_name("lite_child.py").resolve())],
                input=code.encode(),stdout=stream,stderr=subprocess.STDOUT,timeout=30,cwd=d,
                env={"PATH":"/usr/bin","LANG":"C.UTF-8","TZ":"UTC","HOME":str(d),"TMPDIR":str(d)})
            rc=ret.returncode
        except subprocess.TimeoutExpired:
            rc=124
        stream.seek(0)
        out=stream.read().decode(errors="replace")
    after=inventory(d)
    diff=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    return f"exit={rc} changed={diff}\n"+truncate_text(out,6000),rc,diff

def run_one(client, taskdir, out, max_steps, max_seconds):
    task=json.loads((taskdir/"task.json").read_text())
    rows=history_text(json.loads((taskdir/"chat_history.json").read_text()))
    mem=KeywordChunkMemory(rows)
    testbed=taskdir/"testbed"
    files=inventory(testbed)
    run_id=out.name+"_"+taskdir.name
    tr=TraceLogger(out/"traces",run_id,task["id"],client.base_url)
    req={key:task[key] for key in ("intent","user","date","weekday","time")}
    messages=[{"role":"system","content":SYSTEM},
              {"role":"user","content":"Historical conversations (memory, not new tasks):\n"+"\n".join(rows)+
               "\n\nEnd of memory. Current files: "+json.dumps(sorted(files))+
               "\nCurrent task.json fields: "+json.dumps(req,ensure_ascii=False)+
               "\nRelevant dialogue excerpts (retrieved automatically; confirm against history):\n"+mem.search(task["intent"],10)+
               "\nComplete the current intent now using the tools."}]
    print(now_iso(),"BEGIN",run_id,len(messages[1]["content"]),flush=True)
    start=real_monotonic()
    p=c=step=0
    done=False
    reason="max_steps"
    try:
        while step<max_steps:
            if real_monotonic()-start>=max_seconds or c>=12000 or p+c>=220000:
                reason="time_or_token_limit"
                break
            step+=1
            messages=compact_messages(messages,max_tokens=21500,keep_recent_tools=3)
            t=now_iso()
            try:
                res=client.chat(messages,tools=TOOLS,max_tokens=3072,temperature=0.0)
            except Exception as exc:
                tr.log_llm(step=step,request_id="",start=t,end=now_iso(),messages=messages,tools=TOOLS,
                           output={},usage={},ttft_ms=None,error=str(exc))
                raise
            p+=int(res.usage.get("prompt_tokens",0))
            c+=int(res.usage.get("completion_tokens",0))
            tr.log_llm(step=step,request_id=res.request_id,start=res.start_iso,end=res.end_iso,messages=messages,
                       tools=TOOLS,output=res.message,usage=res.usage,ttft_ms=res.ttft_ms,tpot_ms=res.tpot_ms,e2e_ms=res.e2e_ms)
            messages.append(res.message)
            print(now_iso(),run_id,step,res.usage.get("completion_tokens"),"tokens",flush=True)
            if not res.tool_calls:
                if not res.content.strip() or inventory(testbed)==files:
                    messages.append({"role":"user","content":"No saved output detected. Use execute_python to perform the current task, then check your work."})
                    continue
                done=True
                reason="model_finished"
                break
            for call in res.tool_calls:
                fn=call.get("function",{})
                name=fn.get("name","")
                args=fn.get("arguments","{}")
                ts=real_monotonic()
                changed=[]
                try:
                    if isinstance(args,str):
                        args=json.loads(args)
                    if name=="execute_python":
                        observation,rc,changed=execute(testbed,args["code"])
                    elif name=="search_memory":
                        observation,rc=mem.search(args["query"],min(max(1,int(args.get("top_k",8))),20)),0
                    else:
                        raise ValueError(f"Unknown tool: {name}")
                except Exception as exc:
                    observation,rc=f"{type(exc).__name__}: {exc}",1
                tr.log_tool(step=step,tool=name,args=args,result=observation,exit_code=rc,
                            duration_ms=round(1000*(real_monotonic()-ts)),files_changed=changed)
                messages.append({"role":"tool","tool_call_id":call.get("id",""),"content":observation})
                print(now_iso(),name,"rc",rc,"changed",changed,flush=True)
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        print("ERROR",reason,flush=True)
    finally:
        ms=round((real_monotonic()-start)*1000)
        svc=tr.log_finish(status="completed" if done else "failed",reason=reason,steps=step,
                          prompt_tokens=p,completion_tokens=c,duration_ms=ms)
    summary=dict(id=task["id"],run_id=run_id,reason=reason,steps=step,prompt_tokens=p,completion_tokens=c,
                 duration_ms=ms,request_count_matches=svc.get("request_count_matches"),before=files,after=inventory(testbed))
    with (out/"cases.jsonl").open("a") as f:
        print(json.dumps(summary,ensure_ascii=False),file=f)
    print(now_iso(),"END",run_id,reason,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-dir",required=True,type=Path)
    ap.add_argument("--base-url",default="http://127.0.0.1:8102/v1")
    ap.add_argument("--model",default="qwen3.8-27b")
    ap.add_argument("--max-steps",type=int,default=14)
    ap.add_argument("--max-seconds",type=int,default=1200)
    args=ap.parse_args()
    out=args.run_dir.resolve()
    tasks=sorted(d.parent for d in (out/"workspace").glob("*/task.json"))
    if len(tasks)!=5 or (out/"cases.jsonl").exists() or (out/"results.json").exists():
        raise ValueError("Use a new prepared five-task workspace")
    (out/"traces").mkdir(exist_ok=False)
    client=OpenAIStreamClient(args.base_url,args.model,timeout=240,enable_thinking=False)
    for taskdir in tasks:
        run_one(client,taskdir,out,args.max_steps,args.max_seconds)

if __name__=="__main__":
    main()
