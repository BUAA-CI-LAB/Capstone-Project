"""Stage-specific initial reads; dependencies remain available through read_file."""
STABLE_DEPENDENCIES = frozenset({'windows.js', 'app.js', 'resize.js', 'snap.js', 'fs.js'})


def source_selection(stage, hashes):
    omitted = sorted(path for path in hashes if stage == 'files-notes' and path in STABLE_DEPENDENCIES)
    selected = sorted(set(hashes) - set(omitted))
    return {'stage': stage, 'selected_paths': selected, 'not_preloaded_paths': omitted,
            'note': '只控制初始读取；未预载依赖仍列出真实哈希，可由模型read_file按需读取，非源码摘要或性能实验。'}
