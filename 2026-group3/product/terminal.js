(function () {
  'use strict';

  var cwd = '/';

  function resolvePath(input) {
    if (!input) return cwd;
    var p = input[0] === '/' ? input : (cwd === '/' ? '/' + input : cwd + '/' + input);
    var parts = p.split('/');
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var seg = parts[i];
      if (seg === '' || seg === '.') continue;
      if (seg === '..') { out.pop(); continue; }
      out.push(seg);
    }
    return '/' + out.join('/');
  }

  function setStatus(state, text) {
    var el = document.getElementById('terminal-status');
    el.setAttribute('data-state', state);
    el.textContent = text;
  }

  function appendOutput(text) {
    var out = document.getElementById('terminal-output');
    out.textContent += text + '\n';
    out.scrollTop = out.scrollHeight;
  }

  function setLastOutput(text) {
    document.getElementById('terminal-last-output').textContent = text;
  }

  function setCwd(path) {
    cwd = path;
    document.getElementById('terminal-cwd').textContent = cwd;
  }

  function runCommand(raw) {
    var input = raw.trim();
    appendOutput('$ ' + input);
    if (!input) {
      setLastOutput('');
      setStatus('error', '空命令');
      return;
    }
    var parts = input.split(/\s+/);
    var cmd = parts[0];
    var args = parts.slice(1);
    var fs = window.Desktop.fs;
    var result = '';
    var state = 'ok';
    var msg = 'ok';

    try {
      if (cmd === 'help') {
        result = '可用命令: help, pwd, ls [path], cd path, mkdir path, touch path, cat path, rm path';
      } else if (cmd === 'pwd') {
        result = cwd;
      } else if (cmd === 'ls') {
        var target = resolvePath(args[0] || '.');
        var items = fs.list(target);
        result = items.map(function (it) {
          return it.type === 'directory' ? it.name + '/' : it.name;
        }).join('\n');
      } else if (cmd === 'cd') {
        if (args.length !== 1) throw new Error('cd 需要一个路径参数');
        var dir = resolvePath(args[0]);
        var entries = fs.list(dir);
        setCwd(dir);
        result = dir;
      } else if (cmd === 'mkdir') {
        if (args.length !== 1) throw new Error('mkdir 需要一个路径参数');
        fs.mkdir(resolvePath(args[0]));
        result = '已创建目录: ' + resolvePath(args[0]);
      } else if (cmd === 'touch') {
        if (args.length !== 1) throw new Error('touch 需要一个路径参数');
        var fp = resolvePath(args[0]);
        try {
          fs.readFile(fp);
        } catch (e) {
          fs.writeFile(fp, '');
        }
        result = '文件已就绪: ' + fp;
      } else if (cmd === 'cat') {
        if (args.length !== 1) throw new Error('cat 需要一个路径参数');
        result = fs.readFile(resolvePath(args[0]));
      } else if (cmd === 'rm') {
        if (args.length !== 1) throw new Error('rm 需要一个路径参数');
        fs.remove(resolvePath(args[0]));
        result = '已删除: ' + resolvePath(args[0]);
      } else {
        throw new Error('未知命令: ' + cmd);
      }
    } catch (e) {
      state = 'error';
      msg = e.message || String(e);
      result = msg;
    }

    setLastOutput(result);
    appendOutput(result);
    setStatus(state, msg);
  }

  document.addEventListener('DOMContentLoaded', function () {
    var input = document.getElementById('terminal-input');
    var runBtn = document.getElementById('terminal-run');
    if (!input || !runBtn) return;

    function submit() {
      var val = input.value;
      input.value = '';
      runCommand(val);
    }

    runBtn.addEventListener('click', submit);
    input.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') submit();
    });
  });
})();
