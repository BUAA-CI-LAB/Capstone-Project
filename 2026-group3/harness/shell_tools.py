"""Read-only native shell utilities within the task's product directory."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


OUTPUT_LIMIT = 8192


def shell_command(root, resolve, command, timeout):
    if not isinstance(command, str) or len(command) > 2000:
        raise ValueError('command must be a short string')
    words = shlex.split(command)
    if not words:
        raise ValueError('Empty command')
    verb, args = words[0], words[1:]
    # Accept ordinary spellings of the fixed, bounded operations as well.
    if verb == 'grep' and args[:1] == ['-n']:
        args = args[1:]
    if verb == 'wc' and args[:1] == ['-l']:
        args = args[1:]
    if verb == 'ls' and args[:1] in (['-l'], ['-a'], ['-la'], ['-al']):
        args = args[1:]
    if verb == 'pwd' and not args:
        argv = []
    elif verb == 'ls' and len(args) <= 1:
        target = root if not args or args == ['.'] else resolve(args[0])
        argv = ['-la', '--', str(target)]
    elif verb in ('wc', 'head', 'tail') and len(args) == 1:
        target = resolve(args[0])
        if not target.is_file():
            raise ValueError('Expected a regular product file')
        argv = (['-l'] if verb == 'wc' else ['-n', '40']) + ['--', str(target)]
    elif verb == 'grep' and len(args) == 2:
        pattern, name = args
        target = resolve(name)
        if not target.is_file():
            raise ValueError('Expected a regular product file')
        argv = ['-F', '-n', '-m', '50', '--', pattern, str(target)]
    else:
        raise ValueError('Supported commands: pwd; ls [path]; wc [-l] file; head file; tail file; grep [-n] literal file. No pipes or redirects.')
    executable = shutil.which(verb)
    if os.name == 'posix':
        executable = str(Path('/usr/bin') / verb)
    if not executable or not Path(executable).is_file():
        raise ValueError(f'Utility {verb} is not installed')
    if timeout <= 0:
        raise ValueError('No remaining command time')
    # No command interpreter, arbitrary options or inherited secret environment.
    env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'} if os.name == 'posix' else None
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            done = subprocess.run([executable, *argv], cwd=root, env=env,
                                  stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                  timeout=min(timeout, 15), check=False)
            exit_code, timed_out = done.returncode, False
        except subprocess.TimeoutExpired:
            exit_code, timed_out = None, True
        result = {'command': command, 'exit_code': exit_code, 'timed_out': timed_out}
        for name, stream in [('stdout', stdout), ('stderr', stderr)]:
            size = stream.tell()
            stream.seek(0)
            result[name] = stream.read(OUTPUT_LIMIT).decode('utf8', errors='replace')
            result[name+'_truncated'] = size > OUTPUT_LIMIT
        if timed_out:
            result['error'] = 'shell_timeout'
        elif exit_code and not (verb == 'grep' and exit_code == 1):
            result['error'] = 'shell_nonzero_exit'
        return result
