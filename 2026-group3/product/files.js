(function () {
  'use strict';

  var currentDir = '/';
  var selected = null;

  function $(id) { return document.getElementById(id); }

  function setStatus(state, text) {
    var el = $('files-status');
    el.setAttribute('data-state', state);
    el.textContent = text || '';
  }

  function validName(name) {
    if (!name) return false;
    if (name.indexOf('/') !== -1 || name.indexOf('\\') !== -1) return false;
    if (name === '.' || name === '..') return false;
    return true;
  }

  function joinPath(dir, name) {
    if (dir === '/') return '/' + name;
    return dir + '/' + name;
  }

  function render() {
    var listEl = $('files-list');
    listEl.innerHTML = '';
    var items;
    try {
      items = window.Desktop.fs.list(currentDir);
    } catch (e) {
      setStatus('error', e.message);
      return;
    }
    items.forEach(function (item) {
      var div = document.createElement('div');
      div.className = 'files-item';
      div.setAttribute('data-testid', 'files-item');
      div.setAttribute('data-name', item.name);
      div.setAttribute('data-type', item.type);
      div.textContent = item.type === 'directory' ? item.name + '/' : item.name;
      if (selected && selected.path === item.path) {
        div.classList.add('selected');
      }
      div.addEventListener('click', function () {
        selected = item;
        render();
      });
      div.addEventListener('dblclick', function () {
        if (item.type === 'directory') {
          navigateTo(item.path);
        } else {
          openInNotes(item.path);
        }
      });
      listEl.appendChild(div);
    });
  }

  function navigateTo(path) {
    try {
      window.Desktop.fs.list(path);
    } catch (e) {
      setStatus('error', e.message);
      return;
    }
    currentDir = path;
    selected = null;
    $('files-path').value = currentDir;
    setStatus('ok', '已打开 ' + currentDir);
    render();
  }

  function openInNotes(path) {
    window.Desktop.windows.open('notes');
    window.Desktop.windows.focus('notes');
    var notesPath = document.getElementById('notes-path');
    var notesEditor = document.getElementById('notes-editor');
    var notesStatus = document.getElementById('notes-status');
    notesPath.value = path;
    try {
      var content = window.Desktop.fs.readFile(path);
      notesEditor.value = content;
      notesStatus.setAttribute('data-state', 'ok');
      notesStatus.textContent = '已打开 ' + path;
    } catch (e) {
      notesStatus.setAttribute('data-state', 'error');
      notesStatus.textContent = e.message;
    }
  }

  function createItem(type) {
    var name = $('files-name').value.trim();
    if (!validName(name)) {
      setStatus('error', '名称无效：不能为空、不能含斜杠、不能是 . 或 ..');
      return;
    }
    var target = joinPath(currentDir, name);
    try {
      var items = window.Desktop.fs.list(currentDir);
      for (var i = 0; i < items.length; i++) {
        if (items[i].name === name) {
          setStatus('error', '已存在同名项：' + name);
          return;
        }
      }
      if (type === 'directory') {
        window.Desktop.fs.mkdir(target);
      } else {
        window.Desktop.fs.writeFile(target, '');
      }
      setStatus('ok', '已创建 ' + name);
      $('files-name').value = '';
      render();
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function deleteSelected() {
    if (!selected) {
      setStatus('error', '请先选中一个项目');
      return;
    }
    try {
      window.Desktop.fs.remove(selected.path);
      setStatus('ok', '已删除 ' + selected.name);
      selected = null;
      render();
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function renameSelected() {
    if (!selected) {
      setStatus('error', '请先选中一个项目');
      return;
    }
    var name = $('files-name').value.trim();
    if (!validName(name)) {
      setStatus('error', '名称无效：不能为空、不能含斜杠、不能是 . 或 ..');
      return;
    }
    var parent = selected.path === '/' ? '/' : selected.path.slice(0, selected.path.lastIndexOf('/'));
    if (parent === '') parent = '/';
    var dest = joinPath(parent, name);
    if (dest === selected.path) {
      setStatus('ok', '名称未改变');
      return;
    }
    try {
      window.Desktop.fs.move(selected.path, dest);
      setStatus('ok', '已重命名为 ' + name);
      $('files-name').value = '';
      selected = null;
      render();
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function moveSelected() {
    if (!selected) {
      setStatus('error', '请先选中一个项目');
      return;
    }
    var destDir = $('files-destination').value.trim();
    if (!destDir || destDir[0] !== '/') {
      setStatus('error', '目标目录必须是绝对路径');
      return;
    }
    var dest = joinPath(destDir, selected.name);
    try {
      window.Desktop.fs.move(selected.path, dest);
      setStatus('ok', '已移动到 ' + dest);
      $('files-destination').value = '';
      selected = null;
      render();
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function isTextFile(name) {
    var lower = name.toLowerCase();
    return lower.slice(-4) === '.txt' || lower.slice(-3) === '.md';
  }

  function importFile(file) {
    if (!file || !file.name) {
      setStatus('error', '无效文件');
      return;
    }
    if (!isTextFile(file.name)) {
      setStatus('error', '仅支持 .txt 或 .md 文件');
      return;
    }
    if (!validName(file.name)) {
      setStatus('error', '文件名非法');
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setStatus('error', '文件超过 20 MiB');
      return;
    }
    var target = joinPath(currentDir, file.name);
    var reader = new FileReader();
    reader.onerror = function () {
      setStatus('error', '读取文件失败');
    };
    reader.onload = function () {
      var text = String(reader.result);
      try {
        var items = window.Desktop.fs.list(currentDir);
        for (var i = 0; i < items.length; i++) {
          if (items[i].name === file.name) {
            setStatus('error', '已存在同名文件或目录：' + file.name);
            return;
          }
        }
        window.Desktop.fs.writeFile(target, text);
        setStatus('ok', '已导入 ' + file.name);
        render();
      } catch (e) {
        setStatus('error', e.message);
      }
    };
    reader.readAsText(file, 'utf-8');
  }

  function downloadSelected() {
    if (!selected) {
      setStatus('error', '请先选中一个文件');
      return;
    }
    if (selected.type === 'directory') {
      setStatus('error', '目录不能下载');
      return;
    }
    try {
      var content = window.Desktop.fs.readFile(selected.path);
      var blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = selected.name;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      setStatus('ok', '已下载 ' + selected.name);
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function init() {
    var toolbar = document.querySelector('.files-toolbar');
    if (toolbar) {
      var uploadInput = document.createElement('input');
      uploadInput.id = 'files-upload';
      uploadInput.setAttribute('data-testid', 'files-upload');
      uploadInput.type = 'file';
      uploadInput.accept = '.txt,.md';
      toolbar.appendChild(uploadInput);

      var downloadBtn = document.createElement('button');
      downloadBtn.id = 'files-download';
      downloadBtn.setAttribute('data-testid', 'files-download');
      downloadBtn.textContent = '下载';
      toolbar.appendChild(downloadBtn);

      var renameBtn = document.createElement('button');
      renameBtn.id = 'files-rename';
      renameBtn.setAttribute('data-testid', 'files-rename');
      renameBtn.textContent = '重命名';
      toolbar.appendChild(renameBtn);

      var destInput = document.createElement('input');
      destInput.id = 'files-destination';
      destInput.setAttribute('data-testid', 'files-destination');
      destInput.type = 'text';
      destInput.placeholder = '目标目录绝对路径';
      toolbar.appendChild(destInput);

      var moveBtn = document.createElement('button');
      moveBtn.id = 'files-move';
      moveBtn.setAttribute('data-testid', 'files-move');
      moveBtn.textContent = '移动';
      toolbar.appendChild(moveBtn);
    }
    $('files-upload').addEventListener('change', function () {
      if (this.files && this.files[0]) {
        importFile(this.files[0]);
      }
      this.value = '';
    });
    $('files-download').addEventListener('click', downloadSelected);
    var listEl = $('files-list');
    listEl.addEventListener('dragover', function (e) {
      e.preventDefault();
      e.stopPropagation();
    });
    listEl.addEventListener('drop', function (e) {
      e.preventDefault();
      e.stopPropagation();
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        importFile(e.dataTransfer.files[0]);
      }
    });
    $('files-rename').addEventListener('click', renameSelected);
    $('files-move').addEventListener('click', moveSelected);
    $('files-go').addEventListener('click', function () {
      navigateTo($('files-path').value.trim());
    });
    $('files-parent').addEventListener('click', function () {
      if (currentDir === '/') {
        setStatus('ok', '已在根目录');
        return;
      }
      var idx = currentDir.lastIndexOf('/');
      var parent = idx <= 0 ? '/' : currentDir.slice(0, idx);
      navigateTo(parent);
    });
    $('files-new-directory').addEventListener('click', function () {
      createItem('directory');
    });
    $('files-new-file').addEventListener('click', function () {
      createItem('file');
    });
    $('files-refresh').addEventListener('click', function () {
      render();
      setStatus('ok', '已刷新');
    });
    $('files-delete').addEventListener('click', deleteSelected);
    render();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
