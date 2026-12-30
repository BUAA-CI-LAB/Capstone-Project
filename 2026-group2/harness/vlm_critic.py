"""Native multimodal VLM visual self-check critic using local Qwen3.8-27B."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from uuid import uuid4
from harness.tracer import now_iso
from typing import Any

from harness.llm_client import OpenAIStreamClient
from harness.tracer import TraceLogger

VLM_CRITIC_SYSTEM_PROMPT = (
    "You are an expert architectural visualization and Three.js QA critic.\n"
    "Inspect the provided rendered 3D webpage screenshots carefully and evaluate visual realism,\n"
    "architectural geometry integrity, framing, materials, and lighting.\n"
    "Check specifically for:\n"
    "1. Inverted/black/missing roofs, walls, or broken geometry.\n"
    "2. Floating, sunken, detached, or stray protruding beams/objects.\n"
    "3. Foreground objects blocking the main hero landmark or bad camera framing.\n"
    "4. Unrealistic garish textures, flat grey boxes, or blank/washed-out lighting.\n"
    "5. Clear landmark silhouette, architectural hierarchy, and clean non-obstructive UI.\n\n"
    "Check the subject actually requested for each shot. A close-up can intentionally crop its subject.\n"
    "Locate specific defects by screenshot and building. Be concise. Return ONLY valid JSON with exact keys:\n"
    '{"passed": true|false, "score": 1-10, "summary": "concise 1-2 sentence assessment", '
    '"defects": ["specific visual defect if any"], "fixes": ["concrete Three.js fix if any"]}'
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_STAGE_SUBJECTS = {
    "m1-foundation": "Base city, camera and atmosphere. Three empty plots are reserved for the next stages.",
    "m1b-city-light": "Check light, landscape, streets and building variety. Three reserved plots await landmarks.",
    "m2a-taihe": "Taihe Hall, double eaves and stone terrace. The outer palace and canal follow next.",
    "m2b-terrace": "Review the terrace, stairs and ramp of the existing Taihe Hall. Its roof and columns must remain visible.",
    "m2c-eaves": "Existing Taihe Hall including its terrace. Review painted eaves, plaque, timberwork and lighting. The outer palace follows next.",
    "m1c-streets": "Distant windows, streets, ridges and sunlight around Taihe Hall. Other clear areas are reserved for future districts.",
    "m1d-blocks": "Check low-rise neighborhoods on both sides of the imperial precinct, the clear boulevard and evening lights. The CBD and Olympic sites await construction.",
    "m2-forbidden-city": "The imperial precinct, including Taihe Hall, gate, bridges and palace silhouette.",
    "m3a-cctv": "CCTV loop, angled legs, overhang and podium. Other CBD towers follow next.",
    "m3-cbd": "The CBD skyline with the broad CCTV opening and the flared crown of CITIC Tower.",
    "m4-olympic": "Olympic Green, warm stadium bowl under silver lattice, blue ETFE and observation tower.",
    "m2d-districts": "The palace in its own wooded setting and gateway approach. The other districts are in separate chapters.",
    "m2e-grove": "Continuity of the tree canopy outside the palace, dawn or dusk haze, and the foothills. Check the sightlines to the roof, terrace and bridges.",
    "m4b-framing": "Desktop cinematography through three geographically separate districts. Each view must show only one district. UI and labels follow later.",
    "m5-scroll-ui": "Complete exhibition. Review all visible controls, labels, composition and scene quality.",
    "m5d-twilight": (
        "At .48 check the sunset through the CCTV opening and its entrance. At .55 and 1 check "
        "the whole skyline. At .615 and .655 the camera frames only the crown and upper floors of "
        "China Zun. Look closely for detached fins, overhanging edges or interruptions in the glazing."
    ),
    "m5e-park": (
        "At .69 check the open stadium bowl, stands and pitch. At .775 check the steel weave, "
        "entrances, planting and sightline. At .82 check all three venues. From .89 the shot isolates "
        "the Water Cube. Check the membrane, illuminated entrance and reflection on the south pool."
    ),
    "m5f-exhibit": (
        "Read the titles and captions over their actual backgrounds and inspect the buttons, "
        "active chapter, anchors and gold outline. Flag clipping, collision, poor contrast and "
        "overlays that obscure the landmarks. Name the affected control and its screen location."
    ),
    "m5i-swifts": (
        "Look for small, curved bird silhouettes in the upper-left sky at 0 and upper right at .25. "
        "Assess their shape, spacing and scale against the roofs at those shots. Check for stray "
        "triangles or birds crossing the title. Wing deformation is measured separately on the mesh."
    ),
    "m5j-explore": (
        "In the resting tour, check whether the bottom right 自由探索 control is legible and "
        "fits alongside existing buttons. The flight panel is intentionally closed before user "
        "input. Keyboard, pointer input, camera movement and return are checked separately."
    ),
    "m5k-clearance": (
        "Review the normal tour for any framing or rendering regression. Keep attention on the "
        "architecture. Free-flight bounds and collisions are tested with separate input sequences."
    ),
}


def encode_screenshot_jpeg(path: Path, max_width: int = 896, quality: int = 86) -> str:
    """Downscale screenshot cleanly and encode as base64 JPEG data URL."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
                rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"


def _parse_critique_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if (isinstance(obj, dict) and type(obj.get("passed")) is bool
                    and type(obj.get("score")) in (int, float) and 1 <= obj["score"] <= 10):
                return {
                    "passed": obj["passed"],
                    "score": obj["score"],
                    "summary": str(obj.get("summary", "")).strip(),
                    "defects": [str(x) for x in (obj.get("defects") or [])][:6],
                    "fixes": [str(x) for x in (obj.get("fixes") or [])][:6],
                }
        except Exception:
            pass
    return {
        "passed": False,
        "score": 0,
        "summary": text[:300] if text else "VLM review completed (unstructured response).",
        "defects": [],
        "fixes": [],
    }


class VLMVisualCritic:
    """Stateless multimodal screenshot reviewer backed by the local vLLM VLM."""

    def __init__(
        self,
        client: OpenAIStreamClient,
        tracer: TraceLogger | None = None,
        max_images: int = 2,
    ) -> None:
        self.client = client
        self.tracer = tracer
        self.max_images = max_images

    def review(
        self,
        screenshots: list[str | Path],
        *,
        step: int = 0,
        focus: str = "",
        geo_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        paths = [Path(p) for p in screenshots if Path(p).is_file()][: self.max_images]
        if not paths:
            return {"ok": False, "error": "No screenshot files available for VLM visual review."}

        intro_lines = [
            f"Review these {len(paths)} rendered 3D screenshots.",
            f"Module focus: {focus or 'Architectural quality, silhouette accuracy, framing, lighting, and material realism.'}",
        ]
        subject = _STAGE_SUBJECTS.get(getattr(self.tracer, "module", ""))
        if subject:
            intro_lines.append("Current construction stage: " + subject)
        if geo_summary:
            view_states = []
            for view in (geo_summary.get("views") or {}).values():
                if Path(view.get("screenshot") or "") not in paths:
                    continue
                state = view.get("app_state") or {}
                if not isinstance(state, dict) or "progress" not in state:
                    continue
                view_states.append({"file": Path(view["screenshot"]).name, "requested": view.get("query"),
                                    "actual": {k: state.get(k) for k in ("progress", "chapter", "mode")},
                                    "visible_districts": view.get("visible_landmarks"),
                                    "projected_bounds_before_occlusion": {
                                        k: v.get("rect") for k, v in (view.get("projected") or {}).items()
                                        if v.get("rect")
                                    },
                                    "viewport": view.get("viewport"),
                                    "camera": (view.get("camera") or {}).get("position")})
            if view_states:
                intro_lines.append("Check each query against its observed view, including unexpected resets. "
                                   + json.dumps(view_states, ensure_ascii=False))
            compact_geo = {
                "total_meshes": geo_summary.get("total_meshes"),
                "total_triangles": geo_summary.get("total_triangles"),
                "landmarks": {
                    k: {
                        "size": v.get("size"),
                        "ground_gap": v.get("ground_gap"),
                        "mesh_count": v.get("mesh_count"),
                    }
                    for k, v in (geo_summary.get("landmarks") or {}).items()
                },
            }
            intro_lines.append("Geometry in memory across all districts, including hidden ones: "
                               + json.dumps(compact_geo, ensure_ascii=False))
            if geo_summary.get("geometry_errors"):
                issues = json.dumps(geo_summary["geometry_errors"], ensure_ascii=False)
                intro_lines.append("Geometry probes failed. Compare the two views and identify the "
                                   "most likely underlying cause of these failures: " + issues[:1200])

        user_content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(intro_lines)}]
        for p in paths:
            user_content.append({"type": "text", "text": f"Screenshot ({p.name}):"})
            user_content.append({
                "type": "image_url",
                "image_url": {"url": encode_screenshot_jpeg(p)},
            })

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": VLM_CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        try:
            started = now_iso()
            if self.tracer:
                path = self.tracer.msgs_dir / f"{step:04d}-vlm-{uuid4().hex[:8]}.json"
                path.write_text(json.dumps({"messages": messages, "tools": None}, ensure_ascii=False), encoding="utf-8")
                self.tracer.vlm_input_path = f"traces/{self.tracer.run_id}/msgs/{path.name}"
            resp = self.client.chat(messages, tools=None, temperature=0.0, max_tokens=640)
            critique = _parse_critique_json(resp.content)
            result = {
                "ok": True,
                "request_id": resp.request_id,
                "screenshots": [str(p) for p in paths],
                "ttft_ms": resp.ttft_ms,
                "tpot_ms": resp.tpot_ms,
                "usage": resp.usage,
                **critique,
            }
            if self.tracer is not None:
                self.tracer.log_vlm(
                    step=step,
                    request_id=resp.request_id,
                    start=resp.start_iso,
                    end=resp.end_iso,
                    screenshots=[str(p) for p in paths],
                    focus=focus,
                    output=resp.content,
                    critique=critique,
                    usage=resp.usage,
                    ttft_ms=resp.ttft_ms,
                    tpot_ms=resp.tpot_ms,
                    e2e_ms=resp.e2e_ms,
                )
            return result
        except Exception as exc:
            if self.tracer is not None:
                self.tracer.log_vlm(
                    step=step,
                    request_id="chatcmpl-vlm-error",
                    start=started,
                    end=now_iso(),
                    screenshots=[str(p) for p in paths],
                    focus=focus,
                    output="",
                    critique=None,
                    usage={},
                    ttft_ms=None,
                    error=str(exc),
                )
            return {"ok": False, "error": f"VLM visual review failed: {exc}"}
