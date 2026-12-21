"""Stage-specific initial reads; dependencies remain available through read_file."""
STABLE_DEPENDENCIES = frozenset({'windows.js', 'app.js', 'resize.js', 'snap.js', 'fs.js'})
FILE_STAGES = frozenset({'file-move', 'file-text', 'file-media'})
WORKSPACE_STAGES = frozenset({'study-widgets','focus-layout','todos','focus','restore','transfer'})
UI_STAGES = WORKSPACE_STAGES | frozenset({'ui-shell', 'ui-apps'}) | FILE_STAGES
APP_STAGES = frozenset({'files-notes', 'terminal-calculator', 'desktop-settings'}) | UI_STAGES


def source_selection(stage, hashes):
    if stage == 'transfer':
        selected = [x for x in ('workspace-transfer.js','ui-menu.js') if x in hashes]
        return dict(stage=stage,selected_paths=selected,not_preloaded_paths=sorted(set(hashes)-set(selected)),
                    note='迁移只预载迁移脚本和窗口恢复脚本。index.html 仅按需读取末尾。')
    if stage == 'study-widgets':
        selected = [p for p in ('styles.css', 'todo.js' if 'todo.js' in hashes else 'ui-menu.js') if p in hashes]
        return dict(stage=stage, selected_paths=selected, not_preloaded_paths=sorted(set(hashes)-set(selected)),
                    note='优先使用现有待办容器和 styles.css，计数说明可用伪元素。')
    if stage == 'focus-layout':
        selected = [x for x in ('focus.js', 'focus.css') if x in hashes]
        if 'focus.js' not in selected and 'ui-menu.js' in hashes:
            selected.append('ui-menu.js')
        return dict(stage=stage, selected_paths=selected, not_preloaded_paths=sorted(set(hashes)-set(selected)),
                    note='只预载番茄钟相关文件，其余按需读取。')
    if stage == 'restore':
        selected = sorted(set(hashes) & {'ui-menu.js', 'windows.js', 'snap.js', 'session.js', 'workspace.js'})
        return dict(stage=stage, selected_paths=selected, not_preloaded_paths=sorted(set(hashes)-set(selected)),
                    note='恢复阶段只预载入口与窗口接口，其他源码用只读Shell局部查询。')
    if stage in WORKSPACE_STAGES:
        selected = sorted(p for p in hashes if p in ('ui-menu.js','todo.js','focus.js','session.js','transfer.js','workspace.js'))
        return dict(stage=stage, selected_paths=selected, not_preloaded_paths=sorted(set(hashes)-set(selected)),
                    note='已预载新增工作区相关脚本，其他源码可按需读取。')
    if stage in FILE_STAGES:
        selected = sorted(p for p in hashes if p in ('fs.js', 'files.js', 'documents.js')
                          or p.startswith('files-'))
        return {'stage': stage, 'selected_paths': selected,
                'not_preloaded_paths': sorted(set(hashes) - set(selected)),
                'note': '文件管理阶段预载文件相关源码，其他文件按需读取。'}
    if stage in UI_STAGES:
        # HTML, CSS and the menu script are sufficient for visual work.
        # Omitted JS dependencies retain hashes and remain readable on demand.
        selected = sorted(path for path in hashes if path.endswith(('.html', '.css')) or path == 'ui-menu.js')
        return {'stage': stage, 'selected_paths': selected,
                'not_preloaded_paths': sorted(set(hashes) - set(selected)),
                'note': 'UI阶段预载HTML、CSS和ui-menu.js，其他实现可按需读取。'}
    dependencies = (STABLE_DEPENDENCIES | {'files.js', 'notes.js', 'terminal.js', 'calculator.js'} if stage == 'desktop-settings'
                    else STABLE_DEPENDENCIES | {'files.js', 'notes.js'} if stage == 'terminal-calculator'
                    else STABLE_DEPENDENCIES if stage == 'files-notes' else frozenset())
    omitted = sorted(path for path in hashes if path in dependencies)
    selected = sorted(set(hashes) - set(omitted))
    return {'stage': stage, 'selected_paths': selected, 'not_preloaded_paths': omitted,
            'note': '只控制初始读取；未预载依赖仍列出真实哈希，可由模型read_file按需读取，非源码摘要或性能实验。'}

