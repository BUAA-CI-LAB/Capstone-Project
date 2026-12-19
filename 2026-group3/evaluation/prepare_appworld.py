"""Check the installed official environment and register the course's five IDs."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from harness.coding_tools import REPO

CONFIG = json.loads((REPO / 'config/appworld_tasks.json').read_text(encoding='utf-8'))


def check(root):
    installed = version('appworld')
    if installed != CONFIG['appworld_version']:
        raise ValueError(f"Expected AppWorld {CONFIG['appworld_version']}, found {installed}")
    from appworld import update_root, load_task_ids
    update_root(str(root))
    membership = {}
    for split in ('train', 'dev', 'test_normal', 'test_challenge'):
        membership[split] = load_task_ids(split)
    ids = CONFIG['task_ids']
    found = {task: [split for split, members in membership.items() if task in members] for task in ids}
    missing = [task for task in ids if not found[task] or not (root / 'data/tasks' / task).is_dir()]
    if missing:
        raise ValueError(f'Course task IDs missing: {missing}; check official data/version')
    if not membership['dev']:
        raise ValueError('No development tasks for environment smoke check')
    path = root / 'data/datasets' / (CONFIG['dataset'] + '.txt')
    expected = '\n'.join(ids) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8').splitlines() != expected.splitlines():
            raise ValueError('Existing course dataset list differs; preserve it and inspect')
    else:
        with path.open('x', encoding='utf-8') as f:
            f.write(expected)
    if load_task_ids(CONFIG['dataset']) != ids:
        raise ValueError('Official dataset reader returned unexpected IDs')
    return {'status': 'ready', 'appworld_version': installed, 'dataset': CONFIG['dataset'],
            'task_ids': ids, 'split_membership': found, 'dev_smoke_task_id': membership['dev'][0]}


def development_subset(root, count=2, *, distinct=False):
    """Choose a reproducible dev-only calibration subset disjoint from course tasks."""
    from appworld import load_task_ids
    if type(count) is not int or count < 1:
        raise ValueError('Development count must be positive')
    eligible = [task for task in load_task_ids('dev') if task not in CONFIG['task_ids']]
    if distinct:
        seen = set(task.rsplit('_', 1)[0] for task in CONFIG['task_ids'])
        candidates = []
        for task in eligible:
            scenario = task.rsplit('_', 1)[0]
            if scenario not in seen:
                candidates.append(task)
                seen.add(scenario)
        eligible = candidates
    ids = eligible[:count]
    if len(ids) != count:
        raise ValueError('Not enough independent development tasks')
    dataset = f'capstone_group3_dev{count}'
    if distinct:
        dataset = f'capstone_group3_devmix{count}'
    path = root / 'data/datasets' / (dataset + '.txt')
    expected = '\n'.join(ids) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8').splitlines() != ids:
            raise ValueError('Existing development dataset list differs')
    else:
        with path.open('x', encoding='utf-8') as stream:
            stream.write(expected)
    if load_task_ids(dataset) != ids:
        raise ValueError('Development list differs from official reader')
    return dataset, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.root.resolve()), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
