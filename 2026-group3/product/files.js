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

  function init() {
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
