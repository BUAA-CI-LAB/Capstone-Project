"""Use V8 function coverage to verify real calls from the exhibit to the local building SDK."""

import argparse
import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MINIMUM = {
    # Include the double eaves of all four corner towers and the hill pavilion.
    "forbidden_city": {"roof": 19, "bridge": 5},
    "cbd": {"prism": 4, "tower": 6, "glass": 8},
    "olympic": {"lattice": 1, "membrane": 1},
}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def check_calls(page, origin, required, source):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda request: errors.append(request.url))
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(
        (origin, "blob:", "data:")) else route.abort("blockedbyclient"))
    session = page.context.new_cdp_session(page)
    session.send("Profiler.enable")
    session.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": False})
    page.goto(origin, wait_until="domcontentloaded", timeout=90000)
    page.wait_for_function("window.__sceneReady === true", timeout=60000)
    for stop in (.25, .55, .82, 1):
        page.evaluate("p=>window.scrollTo(0, p * (document.documentElement.scrollHeight-innerHeight))", stop)
        page.wait_for_function("p=>Math.abs(__app.getState().progress-p)<.003", arg=stop, timeout=30000)
    roots = page.evaluate("Object.keys(window.__landmarks)")
    coverage = session.send("Profiler.takePreciseCoverage")["result"]
    session.send("Profiler.stopPreciseCoverage")
    loaded = set()
    calls = {}
    for script in coverage:
        if not script["url"].startswith(origin):
            continue
        path = unquote(urlsplit(script["url"]).path)
        loaded.add(path)
        if not path.startswith("/vendor/arch/"):
            continue
        name = Path(path).stem
        for item in script["functions"]:
            if item["functionName"] == name and item["ranges"]:
                calls[name] = item["ranges"][0]["count"]
    if "/vendor/arch_sdk.js" not in loaded:
        errors.append("Architecture SDK entry was not loaded")
    # Capture coverage before importing anything in the check. A test import must
    # never count as use of an SDK function or hide an abandoned source file.
    app_modules = {p.relative_to(source).as_posix() for p in (source / "js").rglob("*.js")}
    unused = sorted(path for path in app_modules if "/" + path not in loaded)
    if unused:
        errors.append(f"Unused application modules: {unused}")
    names = sorted({name for root in required for name in MINIMUM[root]})
    identity = page.evaluate("""async names => {
        const main = await import(new URL("vendor/arch_sdk.js", document.baseURI).href);
        const kit = await import(new URL("js/geo_kit.js", document.baseURI).href);
        const same = {};
        for (const name of names) {
            const component = await import(new URL("vendor/arch/" + name + ".js", document.baseURI).href);
            same[name] = typeof main[name] === 'function'
              && main[name] === component[name] && kit[name] === component[name];
        }
        return same;
    }""", names)
    for name in names:
        if not identity.get(name):
            errors.append(f"geo_kit and arch_sdk should both forward the original {name} function")
    for root in required:
        if root not in roots:
            errors.append(f"Missing district {root}")
        for name, minimum in MINIMUM[root].items():
            if calls.get(name, 0) < minimum:
                errors.append(f"Expected at least {minimum} calls to vendor/arch/{name}.js")
    return {"roots": roots, "calls": calls, "same_functions": identity,
            "unused_modules": unused, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "product")
    parser.add_argument("--channel", default=None)
    parser.add_argument("--districts", choices=MINIMUM, nargs="+", default=list(MINIMUM))
    args = parser.parse_args()
    handler = functools.partial(Handler, directory=str(args.source.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel=args.channel, headless=True, args=["--enable-webgl"])
                page = browser.new_page(viewport={"width":1280, "height":720}, service_workers="block")
                result = check_calls(page, f"http://127.0.0.1:{server.server_port}/",
                                     args.districts, args.source.resolve())
                browser.close()
        finally:
            server.shutdown()
    print(json.dumps(result, ensure_ascii=False))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
