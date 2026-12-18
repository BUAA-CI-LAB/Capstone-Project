"""Fixed task/checker registry. Product code cannot select arbitrary commands."""
from typing import NamedTuple


class Stage(NamedTuple):
    task_id: str
    task_file: str
    checker: str
    trace_dir: str


STAGES = {
    'smoke': Stage('D01-smoke', 'D01-smoke.md', 'harness.check_d01', 'd01-smoke'),
    'two-windows': Stage('D01-two-windows', 'D01-two-windows.md', 'harness.check_two_windows', 'd01-two-windows'),
    'window-controls': Stage('D01-window-controls', 'D01-window-controls.md', 'harness.check_window_controls', 'd01-window-controls'),
    'window-snap': Stage('D01-window-snap', 'D01-window-snap.md', 'harness.check_window_snap', 'd01-window-snap'),
    'filesystem': Stage('D02-filesystem', 'D02-filesystem.md', 'harness.check_filesystem', 'd02-filesystem'),
    'files-notes': Stage('D03-files-notes', 'D03-files-notes.md', 'harness.check_files_notes', 'd03-files-notes'),
    'terminal-calculator': Stage('D03-terminal-calculator', 'D03-terminal-calculator.md', 'harness.check_terminal_calculator', 'd03-terminal-calculator'),
    'desktop-settings': Stage('D04-desktop-settings', 'D04-desktop-settings.md', 'harness.check_desktop_settings', 'd04-desktop-settings'),
}


def stage_spec(stage):
    if stage not in STAGES:
        raise ValueError('未知验收阶段')
    return STAGES[stage]
