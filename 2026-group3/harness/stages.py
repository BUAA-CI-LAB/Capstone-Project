"""Fixed task/checker registry. Product code cannot select arbitrary commands."""
from typing import NamedTuple


class Stage(NamedTuple):
    task_id: str
    task_file: str
    checker: str
    trace_dir: str


STAGES = {
    'study-widgets': Stage('S04-study-widgets','S04-study-widgets.md','harness.check_study_widgets','s04-study-widgets'),
    'focus-layout': Stage('S04-focus-layout','S04-focus-layout.md','harness.check_focus_layout','s04-focus-layout'),
    **{name: Stage('S04-' + name, 'S04-' + name + '.md', 'harness.check_' + name, 's04-' + name)
       for name in ('todos', 'focus', 'restore', 'transfer')},
    'smoke': Stage('D01-smoke', 'D01-smoke.md', 'harness.check_d01', 'd01-smoke'),
    'two-windows': Stage('D01-two-windows', 'D01-two-windows.md', 'harness.check_two_windows', 'd01-two-windows'),
    'window-controls': Stage('D01-window-controls', 'D01-window-controls.md', 'harness.check_window_controls', 'd01-window-controls'),
    'window-snap': Stage('D01-window-snap', 'D01-window-snap.md', 'harness.check_window_snap', 'd01-window-snap'),
    'filesystem': Stage('D02-filesystem', 'D02-filesystem.md', 'harness.check_filesystem', 'd02-filesystem'),
    'files-notes': Stage('D03-files-notes', 'D03-files-notes.md', 'harness.check_files_notes', 'd03-files-notes'),
    'terminal-calculator': Stage('D03-terminal-calculator', 'D03-terminal-calculator.md', 'harness.check_terminal_calculator', 'd03-terminal-calculator'),
    'desktop-settings': Stage('D04-desktop-settings', 'D04-desktop-settings.md', 'harness.check_desktop_settings', 'd04-desktop-settings'),
    'ui-shell': Stage('S02-ui-shell', 'S02-ui-shell.md', 'harness.check_ui_shell', 's02-ui-shell'),
    'ui-apps': Stage('S02-ui-apps', 'S02-ui-apps.md', 'harness.check_ui_apps', 's02-ui-apps'),
    'file-move': Stage('S03-file-move', 'S03-file-move.md', 'harness.check_file_move', 's03-file-move'),
    'file-text': Stage('S03-file-text', 'S03-file-text.md', 'harness.check_file_text', 's03-file-text'),
    'file-media': Stage('S03-file-media', 'S03-file-media.md', 'harness.check_file_media', 's03-file-media'),
}


def stage_spec(stage):
    if stage not in STAGES:
        raise ValueError('未知验收阶段')
    return STAGES[stage]


def acceptance_timeout(stage):
    # S02 runs D04 plus additional browser contexts at two viewport sizes.
    stage_spec(stage)
    if stage == 'study-widgets':
        return 240
    if stage in ('focus-layout', 'todos', 'focus', 'restore', 'transfer', 'file-move', 'file-text', 'file-media'):
        return 180
    return 120 if stage in ('ui-shell', 'ui-apps') else 60

