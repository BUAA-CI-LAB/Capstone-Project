(function () {
  'use strict';

  var KEYS = {
    fs: 'desktop_fs_v1',
    settings: 'desktop-settings',
    todos: 'studyos.todos',
    workspace: 'studyos.workspace',
    focus: 'studyos.focusCount'
  };

  function setStatus(state, message) {
    var el = document.querySelector('[data-testid="workspace-status"]');
    if (!el) return;
    el.setAttribute('data-state', state);
    el.textContent = message || '';
  }

  function build() {
    var taskbar = document.querySelector('[data-testid="taskbar"]');
    if (!taskbar) return;

    var status = document.createElement('span');
    status.className = 'workspace-status';
    status.setAttribute('data-testid', 'workspace-status');
    status.setAttribute('data-state', 'idle');

    var exportBtn = document.createElement('button');
    exportBtn.type = 'button';
    exportBtn.textContent = '导出';
    exportBtn.setAttribute('data-testid', 'workspace-export');

    var importBtn = document.createElement('button');
    importBtn.type = 'button';
    importBtn.textContent = '导入';
    importBtn.setAttribute('data-testid', 'workspace-import-btn');

    var importInput = document.createElement('input');
    importInput.type = 'file';
    importInput.accept = '.json,application/json';
    importInput.setAttribute('data-testid', 'workspace-import');
    importInput.style.display = 'none';

    exportBtn.addEventListener('click', function () {
      var payload = {
        format: 'StudyOS',
        version: 1,
        fs: JSON.parse(localStorage.getItem(KEYS.fs) || '{"version":1,"nodes":{}}'),
        settings: JSON.parse(localStorage.getItem(KEYS.settings) || '{"theme":"light","wallpaper":"blue"}'),
        todos: JSON.parse(localStorage.getItem(KEYS.todos) || '[]'),
        workspace: window.Desktop && window.Desktop.workspace && window.Desktop.workspace.capture ? window.Desktop.workspace.capture() : JSON.parse(localStorage.getItem(KEYS.workspace) || '{"windows":[],"notePath":""}'),
        focusCount: JSON.parse(localStorage.getItem(KEYS.focus) || '0')
      };
      var blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = 'studyos-workspace.json';
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      setTimeout(function () {
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      }, 0);
    });

    importBtn.addEventListener('click', function () {
      importInput.click();
    });

    importInput.addEventListener('change', function () {
      var file = importInput.files && importInput.files[0];
      if (!file) return;
      var reader = new FileReader();
      reader.onload = function () {
        try {
          importData(String(reader.result));
        } catch (e) {
          setStatus('error', '导入失败：' + (e && e.message ? e.message : '未知错误'));
        }
      };
      reader.onerror = function () {
        setStatus('error', '导入失败：无法读取文件');
      };
      reader.readAsText(file, 'utf-8');
      importInput.value = '';
    });

    taskbar.appendChild(status);
    taskbar.appendChild(exportBtn);
    taskbar.appendChild(importBtn);
    taskbar.appendChild(importInput);
  }

  function isPlainObject(v) {
    return v && typeof v === 'object' && !Array.isArray(v);
  }

  function isFiniteNumber(v) {
    return typeof v === 'number' && isFinite(v);
  }

  function isAbsolutePath(p) {
    return typeof p === 'string' && p.length > 0 && p.charAt(0) === '/' && p.indexOf('\\') === -1;
  }

  function validateFs(v) {
    if (!isPlainObject(v) || v.version !== 1 || !isPlainObject(v.nodes)) {
      throw new Error('fs 无效');
    }
    Object.keys(v.nodes).forEach(function (path) {
      if (!isAbsolutePath(path)) throw new Error('fs 路径无效');
      var node = v.nodes[path];
      if (!isPlainObject(node)) throw new Error('fs 节点无效');
      if (node.type === 'directory') {
        if (node.children !== undefined && !Array.isArray(node.children)) throw new Error('fs 目录无效');
      } else if (node.type === 'file') {
        if (typeof node.content !== 'string') throw new Error('fs 文件无效');
      } else {
        throw new Error('fs 节点类型无效');
      }
    });
  }

  function validateSettings(v) {
    if (!isPlainObject(v) || (v.theme !== 'light' && v.theme !== 'dark') || (v.wallpaper !== 'blue' && v.wallpaper !== 'sunset')) {
      throw new Error('settings 无效');
    }
  }

  function validateTodos(v) {
    if (!Array.isArray(v)) throw new Error('todos 无效');
    v.forEach(function (t) {
      if (!isPlainObject(t) || typeof t.id !== 'string' || typeof t.title !== 'string' || typeof t.done !== 'boolean') {
        throw new Error('todo 无效');
      }
    });
  }

  function validateWorkspace(v) {
    if (!isPlainObject(v) || !Array.isArray(v.windows) || typeof v.notePath !== 'string') {
      throw new Error('workspace 无效');
    }
    var allowed = { notes: 1, files: 1, terminal: 1, calculator: 1 };
    v.windows.forEach(function (w) {
      if (!isPlainObject(w) || !allowed[w.id]) throw new Error('workspace 窗口无效');
      if (typeof w.minimized !== 'boolean') throw new Error('workspace 窗口状态无效');
      if (w.side !== undefined && w.side !== 'left' && w.side !== 'right') throw new Error('workspace 贴靠无效');
      if (w.side === undefined) {
        ['x', 'y', 'width', 'height'].forEach(function (k) {
          if (!isFiniteNumber(w[k])) throw new Error('workspace 数值无效');
        });
      }
    });
  }

  function importData(text) {
    window.__studyosImporting = true;
    var data;
    try {
      data = JSON.parse(text);
    } catch (e) {
      throw new Error('JSON 解析失败');
    }
    if (!isPlainObject(data)) throw new Error('根对象无效');
    if (data.format !== 'StudyOS' || data.version !== 1) throw new Error('格式或版本无效');
    validateFs(data.fs);
    validateSettings(data.settings);
    validateTodos(data.todos);
    validateWorkspace(data.workspace);
    if (!Number.isInteger(data.focusCount) || data.focusCount < 0) throw new Error('focusCount 无效');
    if (!confirm('确认导入并替换当前数据？')) return;
    var backup = {};
    Object.keys(KEYS).forEach(function (k) { backup[k] = localStorage.getItem(KEYS[k]); });
    try {
      localStorage.setItem(KEYS.fs, JSON.stringify(data.fs));
      localStorage.setItem(KEYS.settings, JSON.stringify(data.settings));
      localStorage.setItem(KEYS.todos, JSON.stringify(data.todos));
      localStorage.setItem(KEYS.workspace, JSON.stringify(data.workspace));
      localStorage.setItem(KEYS.focus, JSON.stringify(data.focusCount));
    } catch (e) {
      Object.keys(KEYS).forEach(function (k) {
        if (backup[k] === null) localStorage.removeItem(KEYS[k]);
        else localStorage.setItem(KEYS[k], backup[k]);
      });
      throw new Error('写入失败，已回滚');
    }
    window.location.reload();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', build);
  } else {
    build();
  }
})();
