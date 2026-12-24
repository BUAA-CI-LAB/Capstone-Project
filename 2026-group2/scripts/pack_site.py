"""Bundle the static site into a double-clickable exhibit without touching product/."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.25.12"
SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.I | re.S)
LINK = re.compile(r"<link\b([^>]*)>", re.I)


def attr(attrs, key):
    match = re.search(rf"""(?:^|\s){key}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", attrs, re.I)
    return (next(s for s in match.groups() if s is not None) if match else "")


def pack(src: Path, esbuild: str) -> bytes:
    def local(url):
        ref = urlsplit(url)
        path = (src / ref.path).resolve()
        if ref.scheme or ref.netloc or not ref.path or not path.is_relative_to(src):
            raise ValueError(f"Expected a relative local path, got {url!r}")
        return "./" + path.relative_to(src).as_posix()

    def bundle(url, flags):
        return subprocess.check_output(
            [esbuild, local(url), "--bundle", "--charset=utf8", "--legal-comments=inline",
             "--minify-whitespace", "--log-level=warning", *flags], cwd=src, timeout=90,
        ).decode("utf-8")

    if subprocess.check_output([esbuild, "--version"], text=True, timeout=10).strip() != VERSION:
        raise RuntimeError(f"Use esbuild {VERSION} for reproducible releases")
    doc = (src / "index.html").read_text(encoding="utf-8-sig")
    aliases = {}
    for match in SCRIPT.finditer(doc):
        if attr(match[1], "type") == "importmap":
            aliases.update(json.loads(match[2])["imports"])
    options = ["--format=esm", "--target=es2020"]
    for name, url in sorted(aliases.items()):
        options.append(f"--alias:{name.rstrip('/')}={local(url)}")
    entries = []

    def script(match):
        kind, url = attr(match[1], "type"), attr(match[1], "src")
        if kind == "importmap":
            return ""
        if not url:
            return match[0]
        if kind != "module":
            raise ValueError(f"Unexpected external classic script {url}")
        entries.append(url)
        data = bundle(url, options)
        if "</script" in data.lower():
            raise ValueError("Unescaped script terminator")
        return '<script type="module">\n' + data + "</script>"

    def stylesheet(match):
        if attr(match[1], "rel") != "stylesheet":
            return match[0]
        data = bundle(attr(match[1], "href"), [])
        if "</style" in data.lower():
            raise ValueError("Unescaped style terminator")
        return "<style>\n" + data + "</style>"

    doc = SCRIPT.sub(script, LINK.sub(stylesheet, doc))
    if len(entries) != 1:
        raise ValueError(f"Expected a single module entry, got {entries!r}")
    notice = (ROOT / "licenses/three-r170.txt").read_text(encoding="utf-8")
    return (doc.rstrip() + "\n<!--\n" + notice.rstrip() + "\n-->\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "product")
    parser.add_argument("--out", type=Path, default=ROOT / ".delivery/Beijing")
    parser.add_argument("--check-index", type=Path, metavar="HTML",
                        help="Verify an existing exhibit against these sources without writing files")
    parser.add_argument("--esbuild", default=shutil.which("esbuild"))
    args = parser.parse_args()
    if not args.esbuild:
        parser.error(f"Pass --esbuild /path/to/esbuild (version {VERSION})")
    src, out = args.source.resolve(), args.out.resolve()
    if not args.check_index and (out.is_relative_to(src) or out.is_relative_to(ROOT / "product")):
        parser.error("The release must be separate from the sources")
    data = pack(src, str(Path(args.esbuild).resolve()))
    if args.check_index:
        path = args.check_index.resolve()
        if not path.is_file() or path.read_bytes() != data:
            parser.error(f"{path} differs from the exhibit built from {src}")
        print(path, len(data), hashlib.sha256(data).hexdigest())
        return
    out.mkdir(parents=True, exist_ok=True)
    html = out / "index.html"
    archive = out / "Beijing-3D.zip"
    html.write_bytes(data)
    with zipfile.ZipFile(archive, "w") as z:
        item = zipfile.ZipInfo(html.name, date_time=(2026, 1, 1, 0, 0, 0))
        item.create_system = 3
        item.external_attr = 0o100644 << 16
        z.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    for path in [html, archive]:
        print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
