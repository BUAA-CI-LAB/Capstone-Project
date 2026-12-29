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
                errors.append(str(m["params"]["exceptionDetails"].get("text"))[:180])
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
    call("Page.addScriptToEvaluateOnNewDocument", source="""
    window.sampleDraws=[];
    for(const K of [WebGLRenderingContext,WebGL2RenderingContext]){
      for(const fn of ['drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced']){
        const old=K.prototype[fn];
        K.prototype[fn]=function(...args){
          if(window.measuring) sampleDraws.push(performance.now());
          return old.apply(this,args);
        }
      }
    }
    """)
    ws.settimeout(100)
    probes=[]
    for w,h in [(1440,900),(390,844)]:
        call("Emulation.setDeviceMetricsOverride",width=w,height=h,mobile=w<500,deviceScaleFactor=1)
        call("Page.navigate",url=f"http://127.0.0.1:{port}/?p=0&measure={w}")
        time.sleep(.5)
        browser.wait_for(lambda:ev(f"location.search.endsWith('={w}') && !!window.__site?.ready"),25)
        time.sleep(.45)
        shot(f'assembly-{w}.png')
        assembly=ev("window.__site.parts")
        rec=ev("""(async()=>{
          const pause=()=>new Promise(res=>requestAnimationFrame(res));
          const c=document.querySelector('canvas'), gl=c.getContext('webgl2')||c.getContext('webgl');
          const ext=gl.getExtension('WEBGL_debug_renderer_info');
          let before=gl.getError();
          const limit=document.documentElement.scrollHeight-innerHeight;
          const sample=()=>[window.__site.progress,window.__site.section,window.__site.cameraPosition];
          const start=sample();
          const scrollFrame=[],drawFrame=[];
          for(let i=0;i<8;i++){scrollTo(0,i*limit/100);await pause()}
          scrollTo(0,0);await pause();await pause();
          window.measuring=true;sampleDraws.length=0;
          let first=await pause(),last=first,n=0;
          for(let i=1;i<=92;i++){
            if(i<=90) scrollTo(0,limit*i/90);
            const t=await pause();
            scrollFrame.push(t-first);
            if(sampleDraws.length>n){drawFrame.push(t-first);n=sampleDraws.length}
            last=t;
          }
          window.measuring=false;
          return {start,end:sample(),elapsed_ms:last-first,raf_ms:scrollFrame,
            draw_ms:drawFrame,draw_calls:n,webgl:[before,gl.getError()],
            renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):'unknown',
            meshes:window.__site.parts.length,errors:window.__site.errors}
        })()""")
        shot(f'exploded-{w}.png')
        if args.mode in ('M15','M16','M17','M18','M19'):
            import math
            end=ev("window.__site.parts")
            travel={int(x['name'][-2:]):[round(b-a,3) for a,b in zip(y['position'],x['position'])] for x,y in zip(end,assembly)}
            rec['travel_mm']=travel
            if any(math.hypot(*v)<.8 for v in travel.values()) or travel[10][0]<=0:
                errors.append("Every ID needs its own displacement between p0 and p1. Table includes dummy zero at index zero. Use id DIRECTLY, never subtract 1. Set dy negative on BOTH sides. Compute raw UNscaled dx dy dz for ALL ids including headband 22..36. Final step addScaledVector with localFrac as scale to ALL raw XYZ after copying startPos, never unscaled add. Keep material cloning.")
            if len(travel)!=41 or any(math.hypot(*v)<.8 for v in travel.values()):
                errors.append("All 41 meshes must separate, including headbands 22..36 in XYZ and stand 41 in Z.")
            for ids,sign in [(range(1,10),-1),(range(10,18),1)]:
                xs=[sign*travel[i][0] for i in ids]
                if min(xs)<=0 or max(xs)-min(xs)<100:
                    errors.append("Outward layer X travel of ids 01..09 must be negative and 10..17 positive, with span >100mm per side.")
            if any(travel[i][0]*sign<1 for ids,sign in [(range(18,22),-1),(range(37,41),1)] for i in ids):
                errors.append("Drivers 18..21 must go left and 37..40 right.")
        t=rec['draw_ms']
        gaps=sorted(v-u for u,v in zip(t,t[1:]))
        rec.update(width=w,height=h,drawn_frames=len(t),fps=round(len(t)*1000/rec['elapsed_ms'],2),
            p95_ms=round(gaps[(95*len(gaps)-1)//100],2) if gaps else None)
        rec['passed']=len(t)>5 and rec['end'][0]>.99 and not any(rec['webgl']) and not rec['errors'] and rec["meshes"]==41
        if w==1440 and args.mode in ('M12','M13','M14'):
            rec['treatment']=ev("""(()=>{let s=getComputedStyle(document.querySelector('.stage'));
            return [s.backgroundImage,getComputedStyle(document.querySelector('.title')).fontSize,
            getComputedStyle(document.querySelector('.eyebrow')).color]})()""")
            rec['passed'] &= 'gradient' in rec['treatment'][0] and rec['treatment'][2] not in ('rgb(127, 168, 255)','rgb(142, 163, 201)')
        if w==1440 and args.mode in ('M13','M14'):
            observed=[]
            ev("scrollTo(0,0);document.activeElement.blur()")
            time.sleep(.5)
            for key in ['ArrowRight','ArrowRight','ArrowLeft','Home','End']:
                for action in ['keyDown','keyUp']:
                    call('Input.dispatchKeyEvent',type=action,key=key,code=key)
                time.sleep(1.1)
                observed.append(ev('window.__site.section'))
            rec['keyboard']=observed
            rec['passed'] &= observed==[1,2,1,0,5]
        if args.mode=='M14':
            import math
            baseline=json.loads((Path(__file__).resolve().parents[1]/'dev-log/baseline-render.json').read_bytes())
            ref=next(x for x in baseline['views'] if x['width']==w)
            target=ev("window.__site.cameraTarget")
            ratio=[math.dist(ref[k][2],target)/math.dist(rec[k][2],target) for k in ['start','end']]
            rec['projection_ratio']=ratio
            rec['passed'] &= 1.18<=ratio[0]<=1.55 and .97<=ratio[1]<=1.03
        if args.mode in ('M18','M19'):
            theme=ev("""(()=>{const stage=document.querySelector('.stage'),layer=getComputedStyle(stage,'::before');
              return [getComputedStyle(document.body).backgroundColor,getComputedStyle(document.querySelector('.title')).color,
                      getComputedStyle(stage).backgroundImage,layer.backgroundImage,layer.content,layer.width,layer.height,layer.opacity,layer.pointerEvents]})()""")
            rec['theme']=theme
            import re
            def color(v):return sum(map(int,re.findall(r'\d+',v)[:3]))
            gradient=('radial-gradient' in theme[2] or ('radial-gradient' in theme[3] and theme[4]!='none'
                and min(float(x.removesuffix('px')) for x in theme[5:7])>125 and float(theme[7])>0 and theme[8]=='none'))
            from PIL import Image
            with Image.open(args.output/f'assembly-{w}.png') as im:
                pixels=im.convert('RGB').getdata()
                rec['warm_pixels']=sum(r>210 and r-g>25 and g-b>22 for r,g,b in pixels)
            if color(theme[0])<590 or color(theme[1])>370 or not gradient or rec['warm_pixels']<w*h*.009:
                errors.append('Use light opaque body background, dark .title, visible orange radial-gradient behind the product on .stage, NOT covering it.')
        if args.mode=='M19':
            bar=ev("""(()=>{const b=document.querySelector('.progress-bar'),r=b.getBoundingClientRect();
                return {x:r.x,y:r.top+r.height/2,w:r.width,role:b.getAttribute('role'),focus:b.tabIndex,label:b.getAttribute('aria-label')}})()""")
            positions=[]
            def progress(target,how):
                time.sleep(.55)
                q=ev("""[window.__site.progress,Number(document.querySelector('.progress-bar').getAttribute('aria-valuenow'))]""")
                positions.append([how,target,*q])
                if abs(q[0]-target)>.012 or q[1] is None or abs(q[1]-q[0]*100)>1.1:
                    errors.append(f'{how}: expected {target} viewport progress and aria-valuenow in sync; actual {q}')
            if bar['role']!='slider' or not bar['label'] or bar['focus']<0:
                errors.append('Use focusable slider with aria-label and tabindex=0 directly on .progress-bar')
            x=lambda p:bar['x']+p*bar['w']
            y=bar['y']
            if w>500:
                call("Input.dispatchMouseEvent",type="mousePressed",x=x(.2),y=y,button="left",buttons=1,clickCount=1)
                progress(.2,'press')
                for v in [.4,.5,.7]:
                    call("Input.dispatchMouseEvent",type="mouseMoved",x=x(v),y=y,button="left",buttons=1)
                    time.sleep(.05)
                call("Input.dispatchMouseEvent",type="mouseReleased",x=x(.7),y=y,button="left",buttons=0,clickCount=1)
                progress(.7,'drag')
            else:
                call('Emulation.setTouchEmulationEnabled',enabled=True,maxTouchPoints=1)
                for kind,v in [('touchStart',.85),('touchMove',.7),('touchMove',.45),('touchEnd',.45)]:
                    call("Input.dispatchTouchEvent",type=kind,touchPoints=[] if kind=='touchEnd' else [dict(x=x(v),y=y,id=1)])
                    time.sleep(.09)
                progress(.45,'touch')
                call('Emulation.setTouchEmulationEnabled',enabled=False)
            shot(f'scrub-{w}.png')
            ev("document.querySelector('.progress-bar').focus({preventScroll:true})")
            for key,n,target in [('Home',1,0),('ArrowRight',5,.05),('End',1,1),('ArrowLeft',5,.95)]:
                for _ in range(n):
                    for action in ['keyDown','keyUp']:
                        call('Input.dispatchKeyEvent',type=action,key=key,code=key)
                    time.sleep(.15)
                progress(target,key)
            ev("document.activeElement.blur();window.scrollTo(0,document.documentElement.scrollHeight)")
            progress(1,'external')
            rec['scrubber']=dict(bar=bar,positions=positions)
        if w==1440 and args.video:
            for i in range(121):
                ev(f"scrollTo(0,(document.documentElement.scrollHeight-innerHeight)*{i}/120)")
                ev("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true))))")
                shot(f'frame-{i:03}.png')
        probes.append(rec)
    return dict(passed=all(r['passed'] for r in probes) and not errors,errors=errors,views=probes)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['product','output','chrome']: ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--mode',default='baseline')
    ap.add_argument('--video',action='store_true')
    browser.verify=verify
    raise SystemExit(browser.check(ap.parse_args()))
