"""Create one isolated workspace per OdysseyBench task.

    python prepare.py --workspace runs/baseline

Each workspace/<task_dir>/ holds what the Harness may see:
    task.json          task intent, user and current date
    chat_history.json  multi-day dialogue with the user
    testbed/           working files: data/, calendar/, emails/
"""
import argparse
import json
import pathlib
import shutil

KIT = pathlib.Path(__file__).resolve().parent
DATA = KIT / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="workspace", help="output directory, one sub-directory per task")
    parser.add_argument("--task", help="only prepare this task, e.g. 3-1/neo/0")
    parser.add_argument("--force", action="store_true", help="overwrite existing task directories")
    args = parser.parse_args()

    root = pathlib.Path(args.workspace)
    tasks = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    for t in tasks:
        if args.task and t["id"] != args.task:
            continue
        dst = root / t["dir"]
        if dst.exists():
            if not args.force:
                print(f"skip {t['id']}: {dst} exists (use --force to overwrite)")
                continue
            shutil.rmtree(dst)
        shutil.copytree(DATA / t["dir"] / "testbed", dst / "testbed")
        for sub in ("data", "calendar", "emails"):
            (dst / "testbed" / sub).mkdir(exist_ok=True)
        shutil.copy(DATA / t["dir"] / "chat_history.json", dst / "chat_history.json")
        task = {k: t[k] for k in ("id", "intent", "user", "date", "weekday", "time")}
        task.update(chat_history="chat_history.json", testbed="testbed")
        (dst / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"prepared {t['id']} -> {dst}")


if __name__ == "__main__":
    main()
