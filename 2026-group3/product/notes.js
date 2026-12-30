(function () {
  'use strict';

  function $(id) { return document.getElementById(id); }

  function setStatus(state, text) {
    var el = $('notes-status');
    el.setAttribute('data-state', state);
    el.textContent = text || '';
  }

  function openFile() {
    var path = $('notes-path').value.trim();
    if (!path) {
      setStatus('error', '请输入文件路径');
      return;
    }
    try {
      var content = window.Desktop.fs.readFile(path);
      $('notes-editor').value = content;
      setStatus('ok', '已打开 ' + path);
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function saveFile() {
    var path = $('notes-path').value.trim();
    if (!path) {
      setStatus('error', '请输入文件路径');
      return;
    }
    var text = $('notes-editor').value;
    try {
      window.Desktop.fs.writeFile(path, text);
      setStatus('ok', '已保存 ' + path);
    } catch (e) {
      setStatus('error', e.message);
    }
  }

  function init() {
    $('notes-open').addEventListener('click', openFile);
    $('notes-save').addEventListener('click', saveFile);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
