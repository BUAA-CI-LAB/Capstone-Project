import asyncio, json, hashlib, os, re, sys, time, subprocess, signal, urllib.request, socket
from pathlib import Path
from contextlib import contextmanager
from appworld import AppWorld
from settings import MODEL, URL, PORT, SEED, GEN, Session
from run_module_css import Trace
from agent import Agent
import office

AW = Path(os.environ["APPWORLD_ROOT"]).resolve()
LITE = Path(os.environ["LITE"]).resolve()
BIN = Path(os.environ["ROOT_AW"]) / "appworld-venv/bin"
COBZA = Path(os.getenv("COBZA", Path.home() / "CobzaAgent"))
IDS = json.loads(Path("official-task-ids.json").read_text())
ENV = "http://127.0.0.1:8188"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(url):
    with urllib.request.urlopen(url, timeout=6) as r:
        return r.read()


def command(log, args):
    with log.open("wb") as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)


@contextmanager
def service(log, args, url, port):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("port occupied")
    with log.open("xb") as f:
        proc = subprocess.Popen(
            args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            for _ in range(1200):
                if proc.poll() != None:
                    raise RuntimeError(f"Start failed, see {log}")
                try:
                    get(url)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(url)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


async def task(run, tid, dataset):
    name = tid.replace("/", "_")
    t = Trace(run / "traces" / name, tid)
    client = Session(t)
    (t.directory / "before.prom").write_bytes(get(URL + "/metrics"))
    start = time.monotonic()
    status = "error"
    try:
        if dataset == "odysseybench":
            status = await asyncio.wait_for(
                office.run(run / "workspace" / name, t, client), 21600
            )
        else:
            with AppWorld(
                task_id=tid,
                experiment_name=run.name,
                remote_environment_url=ENV,
                load_ground_truth=False,
                raise_on_unsafe_syntax=True,
                null_patch_unsafe_execution=True,
                random_seed=SEED,
                max_interactions=180,
            ) as w:
                state = await asyncio.wait_for(Agent(w, t, client).solve(), 21600)
                status = (
                    "submitted"
                    if w.task_completed()
                    else state
                    if state != "finished"
                    else "unfinished"
                )
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            status = "timeout"
        t.record("agent", type="error", error=repr(exc))
    finally:
        await client.close()
        t.record(
            "agent", type="run_end", status=status, duration_s=time.monotonic() - start
        )
        (t.directory / "after.prom").write_bytes(get(URL + "/metrics"))
        print(run.name, tid, status, round(time.monotonic() - start, 2))


def judge(run):
    command(
        run / "judge.log",
        [
            sys.executable,
            LITE / "judge.py",
            "--workspace",
            run / "workspace",
            "--output",
            run / "results.json",
        ],
    )
    command(
        run / "evaluate.log",
        [BIN / "appworld", "evaluate", run.name, "cobza_course_five", "--root", AW],
    )
    verdicts = json.loads(
        (
            AW / "experiments/outputs" / run.name / "evaluations/cobza_course_five.json"
        ).read_text()
    )["individual"]
    results = {
        r["id"]: r["passed"]
        for r in json.loads((run / "results.json").read_text())["results"]
    }
    results.update({k: v["success"] for k, v in verdicts.items()})
    assert set(results) == set(IDS["appworld"] + IDS["odysseybench"]) and all(
        type(x) is bool for x in results.values()
    )
    save(run / "official.json", results)
    print(run.name, "passed", sum(results.values()), "/10", results)


async def pair(tag):
    if not re.fullmatch("[a-z][a-z0-9-]{1,36}", tag):
        raise ValueError("new experiment name required")
    root = Path("private") / tag
    root.mkdir(parents=True, exist_ok=False)
    dataset = AW / "data/datasets/cobza_course_five.txt"
    if not dataset.exists():
        dataset.open("x").write("\n".join(IDS["appworld"]) + "\n")
    assert dataset.read_text().splitlines() == IDS["appworld"]
    files = [
        *Path(".").glob("*.py"),
        *Path("harness").rglob("*.py"),
        Path("official-task-ids.json"),
        Path("run.sh"),
        Path("launch.sh"),
        Path("tools/monitor.sh"),Path("full.yaml"),
    ]
    hashes = {str(f): sha(f) for f in files}
    save(root / "sources.json", hashes)
    save(root / "course.json", {k: sha(LITE / k) for k in ["prepare.py", "judge.py"]})
    for cache in ("bf16",):
        assert hashes == {str(f): sha(f) for f in files}
        run = root / (tag + "-" + cache)
        assert not (AW / "experiments/outputs" / run.name).exists()
        run.mkdir()
        command(
            run / "prepare.log",
            [sys.executable, LITE / "prepare.py", "--workspace", run / "workspace"],
        )
        watch=Path("../watch27b")
        state=json.loads((watch/"status.json").read_text())
        assert state["state"]=="READY" and sha(watch/"full.yaml")==sha(Path("full.yaml"))
        service_log=watch/state["log"]
        log=service_log.read_text()
        assert "dtype=torch.bfloat16" in log and "quantization=None" in log
        models=json.loads(get(URL+"/v1/models"))["data"]
        assert any(m["id"]==MODEL and m["max_model_len"]==32768 for m in models)
        save(run/"config.json",dict(serve=json.loads(log.splitlines()[0]),gen=GEN,model=MODEL,order=IDS["odysseybench"]+IDS["appworld"],service=state))
        (run/"service.log").write_text(log)
        print("Using resident service", run.name,time.ctime())
        with service(run/"sim.log",[sys.executable,"-B","sim.py"],ENV+"/",8188):
            for dataset in ["odysseybench","appworld"]:
                for tid in IDS[dataset]:
                    await task(run,tid,dataset)
        (run/"service.log").write_text(service_log.read_text())
        judge(run)


if __name__=="__main__":asyncio.run(pair(sys.argv[1]))
