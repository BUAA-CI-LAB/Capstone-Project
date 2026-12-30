"""Exercise the final header, live emblem geometry and narrative on real frames."""
from verify_common import assert_base_health, finish_verify, run_inspect
from verify_m2d import WORLD_PROBE, check_location

EXHIBIT_PROBE = """() => {
    const info = (""" + WORLD_PROBE + """)();
    const visible = e => !!e && e.checkVisibility({opacityProperty:true, visibilityProperty:true});
    const mark = document.querySelector('#city-mark');
    const stroke = mark?.querySelector('path,polyline') || mark;
    const name = document.querySelector('.caption.active');
    const lines = name?.querySelector('.cap-body');
    const range = document.createRange();
    if(lines)range.selectNodeContents(lines);
    const boxes = [...document.querySelectorAll('[data-nav],[data-mode],#tour-toggle,#orbit-toggle,#immersive-toggle')]
        .filter(visible).map(el=>el.getBoundingClientRect());
    let overlap=false;
    for(let i=0;i<boxes.length;i++){
        const a=boxes[i];
        if(a.left<0||a.right>innerWidth||a.top<0||a.bottom>innerHeight)overlap=true;
        for(const b of boxes.slice(0,i)){
            if(Math.min(a.right,b.right)-Math.max(a.left,b.left)>2 &&
                Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>2)overlap=true;
        }
    }
    return {...info, overlap,controls:boxes.length,body:visible(lines)&&lines.innerText,
        veil:visible(document.getElementById('veil')),
        lines:[...range.getClientRects()].filter(x=>x.width>2).map(r=>Math.round(r.width)),
        title:document.title, width:visible(mark) && mark.getBoundingClientRect().width,
        length:visible(stroke) && stroke.getTotalLength(), bounds:stroke?.getBBox().width};
}"""


def main():
    errors = []
    positions = [0, .25, .55, .82, 1]
    result = run_inspect('m5f', positions=positions, measurement=EXHIBIT_PROBE)
    assert_base_health(result, errors)
    frames = list(result.get("views", {}).values())
    if len(frames) != len(positions):
        errors.append("Missing chapters")
    strokes = []
    for progress, frame in zip(positions, frames):
        check_location(frame, progress, errors)
        data = frame.get("measurement") or {}
        if data.get("controls", 0) < 11 or data.get("overlap") or data.get("veil"):
            errors.append(f"Controls are missing or obscured at {progress}: {data}")
        if not data.get("body") or len(data.get("lines", [])) != 2:
            errors.append(f"Expected two lines of caption at {progress}, got {data.get('lines')}")
        if "京华漫游" not in data.get("title", ""):
            errors.append("The document title should match the exhibition")
        if (data.get("width") or 0) < 50 or abs((data.get("bounds") or 0) - 20) > .1:
            errors.append(f"Check the full-width skyline at {progress}: {data}")
        strokes.append(round(data.get("length") or 0, 2))
    if len(set(strokes)) < 4:
        errors.append(f"Check shape morph at the stops: {strokes}")
    return finish_verify("m5f-exhibit", result, errors)


if __name__ == "__main__":
    raise SystemExit(main())
