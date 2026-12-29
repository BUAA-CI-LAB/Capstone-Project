"""CDP checks for locally served product. This module contains no webpage edits."""
import argparse, base64, json, os, statistics, time
from pathlib import Path
from urllib.request import urlopen
import importlib.util
spec = importlib.util.spec_from_file_location("browser", Path(__file__).with_name("check-browser.py"))
browser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(browser)

def verify(ws, port, args):
    seq = 0
    errors = []
    def call(method, **params):
        nonlocal seq
        seq += 1
        ws.send(json.dumps(dict(id=seq, method=method, params=params)))
        while True:
            m = json.loads(ws.recv())
            if m.get("method") == "Runtime.exceptionThrown":
                errors.append(str(m["params"]["exceptionDetails"].get("exception",{}).get("description"))[:180])
            if m.get("method") == "Log.entryAdded" and m["params"]["entry"]["level"]=="error":
                errors.append(m["params"]["entry"]["text"][:180])
            if m.get("id") == seq:
                if "error" in m: raise RuntimeError(str(m["error"])[:300])
                return m["result"]
    def ev(expr):
        r=call("Runtime.evaluate",expression=expr,returnByValue=True,awaitPromise=True)
        if "exceptionDetails" in r: raise RuntimeError(str(r["exceptionDetails"])[:260])
        return r["result"].get("value")
    def shot(name):
        data = call('Page.captureScreenshot',format='png',fromSurface=True)
        (args.output/name).write_bytes(base64.b64decode(data["data"]))
    call("Page.enable")
    call("Runtime.enable")
    call("Log.enable")
    call("Emulation.setDeviceMetricsOverride",width=1440,height=900,mobile=False,deviceScaleFactor=1)
    call("Page.navigate",url=f"http://127.0.0.1:{port}/?p=0&navtest=1")
    time.sleep(.6)
    browser.wait_for(lambda:ev("!!window.__site?.ready"),25)
    records=[]
    for action,idx in [('ArrowLeft',0),('ArrowRight',1),('ArrowRight',2),('ArrowLeft',1),
                       ('Home',0),('End',5),('ArrowRight',5),('scroll',2),('click',4),('Home',0)]:
        if action=='scroll':ev('scrollTo(0,(document.documentElement.scrollHeight-innerHeight)*.36)')
        elif action=='click':ev("document.querySelectorAll('.part-nav-link')[4].click()")
        else:
            for event in ('keyDown','keyUp'):
                call('Input.dispatchKeyEvent',type=event,key=action,code=action)
        time.sleep(1.3)
        r=ev("""(()=>{const links=[...document.querySelectorAll('.part-nav-link')];
          return {position:scrollY/(document.documentElement.scrollHeight-innerHeight),
          active:links.findIndex(l=>l.getAttribute('aria-current')==='step'),
          names:links.map(l=>l.textContent.trim()),title:document.querySelector('.eyebrow').textContent,
          caption:document.querySelector('.subtitle')?.textContent}})()""")
        r.update(action=action,expected=idx)
        r['passed']=abs(r['position']-[0,.16,.36,.56,.76,1][idx])<.003 and r['active']==idx and r['names'][idx] in r['title']
        records.append(r)
        if action in ('click','End','scroll') or len(records)==2:shot(str(len(records))+'-'+action+'.png')
    return dict(passed=all(r['passed'] for r in records) and not errors,steps=records,errors=errors)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['product','output','chrome']:ap.add_argument('--'+k,type=Path,required=True)
    browser.verify=verify
    raise SystemExit(browser.check(ap.parse_args()))
