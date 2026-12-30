"""Separate official AppWorld process; exchanges only permitted input and execution results."""
import argparse
import ast
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


# Additional restrictions complement AppWorld's own safety guard. This is not
# an operating-system isolation boundary. Only the official simulated APIs and
# ordinary in-memory computation are intended to be available to generated code.
ALLOWED_IMPORTS = {'calendar', 'collections', 'collections.abc', 'copy', 'datetime', 'decimal',
                   'functools', 'itertools', 'json', 'math', 'operator', 'pendulum', 'pprint',
                   're', 'statistics', 'string', 'textwrap', 'typing', 'bisect', 'heapq', 'random'}
BLOCKED_NAMES = {'open', 'exec', 'eval', 'compile', 'getattr', 'setattr', 'delattr', 'vars', 'globals',
                 'locals', 'dir', 'input', 'breakpoint', 'help', 'exit', 'quit', 'get_ipython',
                 'requester', 'world', 'builtins', 'os', 'sys', 'pathlib', 'subprocess', 'appworld',
                 'inspect', 'importlib', 'getframe', 'read_file', 'write_file'}
BLOCKED_ATTRS = {'read_text', 'read_bytes', 'write_text', 'write_bytes', 'open', 'requester',
                 'models', 'shell', 'ground_truth', 'evaluate', 'close', 'save_state', 'load_state'}


def validate_code(code, allowed_apis=None):
    if not isinstance(code, str) or not code.strip() or len(code) > 20000:
        raise ValueError('Provide nonempty Python code of at most 20000 characters')
    tree = ast.parse(code)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name not in ALLOWED_IMPORTS for alias in node.names):
                raise ValueError('Import only permitted in-memory calculation modules')
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS or any(a.name == '*' for a in node.names):
                raise ValueError('Unsupported import')
        elif isinstance(node, ast.Name):
            if node.id.startswith('_') and node.id != '_' or node.id in BLOCKED_NAMES:
                raise ValueError('Forbidden name: ' + node.id)
            if node.id == 'apis':
                app = parents.get(node)
                api = parents.get(app)
                call = parents.get(api)
                if (not isinstance(app, ast.Attribute) or not isinstance(api, ast.Attribute)
                        or not isinstance(call, ast.Call) or call.func is not api):
                    raise ValueError('Use direct apis.app.api_name(...) calls')
                if allowed_apis is not None and (app.attr, api.attr) not in allowed_apis:
                    raise ValueError('API not available via this task world: ' + app.attr + '.' + api.attr)
        elif isinstance(node, ast.Attribute) and (node.attr.startswith('_') or node.attr in BLOCKED_ATTRS):
            raise ValueError('Forbidden attribute: ' + node.attr)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError('Global introspection is unavailable')
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--max-interactions', type=int, required=True)
    args = parser.parse_args()
    # Reserve stdout for JSON RPC. AppWorld import/setup/cell messages go to the local worker log.
    wire = sys.stdout
    def send(value):
        wire.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')
        wire.flush()
    world = None
    try:
        with redirect_stdout(sys.stderr):
            from appworld import AppWorld, update_root
            update_root(str(args.root))
            world = AppWorld(task_id=args.task_id, experiment_name=args.experiment,
                             load_ground_truth=False, raise_on_unsafe_syntax=True,
                             null_patch_unsafe_execution=True, random_seed=100,
                             max_interactions=args.max_interactions, timeout_seconds=100)
            supervisor = world.task.supervisor
            task_input = {'instruction': world.task.instruction,
                          'supervisor': {key: supervisor[key] for key in ('first_name', 'last_name', 'email', 'phone_number') if key in supervisor}}
            # Public API specifications are used only to validate call names; model
            # obtains details on demand through the documented api_docs APIs.
            allowed = {(app, api) for app, docs in world.task.api_docs.items() for api in docs}
            if ('api_docs', 'show_app_descriptions') not in allowed or ('supervisor', 'complete_task') not in allowed:
                raise ValueError('Unexpected official API-doc format; do not start model execution')
        catalog = {}
        for app, api in sorted(allowed):
            catalog.setdefault(app, []).append(api)
        send({'status': 'ready', 'task': task_input, 'available_api_count': len(allowed), 'public_catalog': catalog})
        for line in sys.stdin:
            request = json.loads(line)
            if request.get('action') == 'close':
                break
            if request.get('action') != 'execute':
                send({'status': 'error', 'output': 'Unsupported worker action', 'completed': False}); continue
            code = request.get('code')
            try:
                validate_code(code, allowed)
            except (ValueError, SyntaxError) as exc:
                send({'status': 'rejected', 'output': str(exc), 'completed': False}); continue
            with redirect_stdout(sys.stderr):
                output = world.execute(code)
                completed = world.task_completed()
            send({'status': 'execution_error' if output.startswith('Execution failed.') else 'ok',
                  'output': output, 'completed': bool(completed)})
    except Exception as exc:
        send({'status': 'worker_error', 'error_type': type(exc).__name__, 'error': str(exc)})
        raise
    finally:
        if world is not None:
            with redirect_stdout(sys.stderr):
                world.close()


if __name__ == '__main__':
    main()
