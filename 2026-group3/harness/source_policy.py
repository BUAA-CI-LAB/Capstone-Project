"""Stage-specific initial reads; dependencies remain available through read_file."""
STABLE_DEPENDENCIES = frozenset({'windows.js', 'app.js', 'resize.js', 'snap.js', 'fs.js'})
APP_STAGES = frozenset({'files-notes', 'terminal-calculator', 'desktop-settings'})


def source_selection(stage, hashes):
    dependencies = (STABLE_DEPENDENCIES | {'files.js', 'notes.js', 'terminal.js', 'calculator.js'} if stage == 'desktop-settings'
                    else STABLE_DEPENDENCIES | {'files.js', 'notes.js'} if stage == 'terminal-calculator'
                    else STABLE_DEPENDENCIES if stage == 'files-notes' else frozenset())
    omitted = sorted(path for path in hashes if path in dependencies)
    selected = sorted(set(hashes) - set(omitted))
    return {'stage': stage, 'selected_paths': selected, 'not_preloaded_paths': omitted,
            'note': '只控制初始读取；未预载依赖仍列出真实哈希，可由模型read_file按需读取，非源码摘要或性能实验。'}
