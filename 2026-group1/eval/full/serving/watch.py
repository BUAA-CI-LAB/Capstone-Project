"""Persistent, single-instance DGX Spark BF16 supervisor. Run inside tmux."""

import fcntl
import json
import logging
import logging.handlers
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from urllib.request import build_opener, ProxyHandler

BASE = Path(__file__).resolve().parent
ROOT = Path.home() / "CobzaAgent"
NAME = "Qwen3.8-27B"
MODEL = ROOT / "models/Qwen" / NAME
HOST, PORT = "127.0.0.1", 8000
INTERVAL, QUIET, MIN_GIB = 15, 60, 68
CMD = [
    str(ROOT / ".venv/bin/vllm"),
    "serve",
    str(MODEL),
    "--config",
    str(BASE / "full.yaml"),
    "--dtype",
    "bfloat16",
]
STOP = threading.Event()
HTTP = build_opener(ProxyHandler({}))
log = logging.getLogger("watch27")


def query(kind, fields):
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-" + kind + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=8,
    )
    return result.stdout.strip()


def snapshot():
    util = int(query("gpu", "utilization.gpu"))
    mem = (
        next(
            int(s.split()[1])
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith("MemAvailable:")
        )
        / 1024**2
    )
    try:
        with socket.socket() as s:
            s.bind((HOST, PORT))
        available = True
    except OSError:
        available = False
    return {
        "gpu_pct": util,
        "available_GiB": round(mem, 3),
        "port_free": available,
    }


def eligible(s):
    return (
        0 <= s["gpu_pct"] <= 5
        and s["available_GiB"] >= MIN_GIB
        and s["port_free"]
    )


def publish(state, **info):
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), state=state, **info)
    encoded = json.dumps(record)
    tmp = BASE / "status.tmp"
    tmp.write_text(encoded + "\n")
    tmp.replace(BASE / "status.json")
    log.info(encoded)


def ready():
    url = f"http://{HOST}:{PORT}"
    with HTTP.open(url + "/health", timeout=4) as r:
        if r.status != 200:
            return False
    with HTTP.open(url + "/v1/models", timeout=4) as r:
        return any(x["id"] == NAME for x in json.load(r)["data"])


def serve():
    logfile = BASE / ("vllm-" + time.strftime("%Y%m%d-%H%M%S") + ".log")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_USE_RUST_FRONTEND="1",
        PYTHONUNBUFFERED="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        MAX_JOBS="2",
    )
    env["PATH"] = str(ROOT / ".venv/bin") + ":/usr/local/cuda/bin:" + env["PATH"]
    cmd = CMD.copy()
    with logfile.open("a") as output:
        output.write(json.dumps(cmd) + "\n")
        output.flush()
        child = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        seen = False
        try:
            while child.poll() is None and not STOP.is_set():
                try:
                    ok = ready()
                except Exception:
                    ok = False
                seen |= ok
                publish(
                    "READY" if ok else "UNHEALTHY" if seen else "LOADING",
                    pid=child.pid,
                    log=logfile.name,
                    endpoint=f"http://{HOST}:{PORT}/v1",
                )
                STOP.wait(30 if ok else 10)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        return child.returncode


def monitor():
    since = None
    while not STOP.is_set():
        try:
            state = snapshot()
        except Exception as e:
            since = None
            publish("CHECK_FAILED", error=str(e))
            STOP.wait(INTERVAL)
            continue
        now = time.monotonic()
        if not eligible(state):
            since = None
        elif since is None:
            since = now
        elapsed = 0 if since is None else now - since
        publish(
            "WAITING" if since is None else "IDLE_CHECK", idle_s=int(elapsed), **state
        )
        if elapsed < QUIET:
            STOP.wait(INTERVAL)
            continue
        if STOP.is_set():
            break
        try:
            rc = serve()
            if not STOP.is_set():
                publish("RETRY", exit_code=rc)
        except Exception as e:
            publish("RETRY", error=str(e))
        since = None
        STOP.wait(180)
    publish("STOPPED")


if __name__ == "__main__":
    os.umask(0o077)
    lock = (BASE / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: STOP.set())
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler())
    log.addHandler(
        logging.handlers.RotatingFileHandler(
            BASE / "watch.log", maxBytes=2000000, backupCount=3
        )
    )
    monitor()
