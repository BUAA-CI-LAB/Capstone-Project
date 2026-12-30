"""Check visibility of the imperial name board, glazed tiles and illuminated facade."""
from PIL import Image, ImageStat

from verify_common import assert_base_health, assert_composition, finish_verify, run_inspect
from verify_m2b import TERRACE_PROBE, check_edges

PLAQUE_PROBE = """() => {
    const T=window.__THREE;
    const hall=window.__scene.getObjectByName('taihe_hall');
    const plaque=hall?.getObjectByName('taihe_plaque');
    if(!hall || !plaque || !T) return null;
    const box=new T.Box3().setFromObject(plaque);
    if(box.isEmpty()) return null;
    const dims=box.getSize(new T.Vector3());
    const center=box.getCenter(new T.Vector3());
    const ray=new T.Raycaster(), eye=window.__camera.position;
    const good=[], missed=[];
    for(const i of [-.32,0,.32]) for(const j of [-.35,0,.35]){
        const point=center.clone().add(new T.Vector3(i*dims.x,j*dims.y,0));
        ray.set(eye,point.clone().sub(eye).normalize());
        const hit=ray.intersectObject(hall,true)[0];
        let n=hit?.object;
        while(n && n!==plaque) n=n.parent;
        if(n===plaque) good.push([i,j]);
        else missed.push({i,j,object:hit?.object.name||hit?.object.geometry?.type});
    }
    return {hits:good.length,missed,size:dims.toArray(),center:center.toArray()};
}"""


def lighting(frame, night):
    problems = []
    with Image.open(frame) as image:
        rgb = image.convert("RGB")
        w,h = rgb.size

        def color(left,top,right,bottom):
            rect = (round(w*left),round(h*top),round(w*right),round(h*bottom))
            return [round(c,1) for c in ImageStat.Stat(rgb.crop(rect)).mean]

        roof = color(.4375,.26,.58,.31)
        if (roof[0] < (91 if night else 115) or roof[0]-roof[2] < 35
                or roof[1] < (43 if night else 62) or roof[2] > 180):
            problems.append(f"At p=.25 {'night' if night else 'dusk'} the upper roof has mean RGB {roof}. "
                            "Give it visible, warm glazed amber tiles and avoid overexposure.")
        wood = color(.39,.49,.63,.54)
        if wood[0] < (46 if night else 63) or wood[0] < wood[2]+18:
            problems.append(f"Front elevation too dark or no longer vermilion, mean RGB {wood}.")
    return problems


def main():
    problems, shots = [], []
    for mode in ("dusk", "night", "day"):
        render = run_inspect("m2c", mode=mode, positions=[.25,.305] if mode=="dusk" else [.25],
                             measurement=TERRACE_PROBE if mode=="day" else PLAQUE_PROBE)
        assert_base_health(render, problems)
        shots.extend(render.get("screenshots", []))
        hero = render["views"].get("p025", {})
        assert_composition(hero, "forbidden_city", problems)
        if mode in ("dusk", "night") and hero.get("screenshot"):
            problems.extend(lighting(hero["screenshot"],mode=="night"))
        if mode == "day":
            problems.extend(check_edges(hero.get("measurement")))
        if mode == "dusk":
            for key, frame in render["views"].items():
                marker = frame.get("measurement")
                if not marker:
                    problems.append(f"{key} missing taihe_plaque on the upper drum")
                elif marker["hits"] < 8 or marker["size"][0] >= marker["size"][1]:
                    problems.append(f"{key} vertical plaque occluded or horizontal. Rays and bounds {marker}")
    render["screenshots"] = shots
    return finish_verify("m2c-eaves", render, problems)


if __name__ == "__main__":
    raise SystemExit(main())
