(function (global) {
  'use strict';

  var STORAGE_KEY = 'desktop_fs_v1';

  function loadStore() {
    try {
      var raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        var data = JSON.parse(raw);
        if (data && typeof data.version === 'number' && data.version >= 1 && data.nodes) {
          return data;
        }
      }
    } catch (e) {
      // ignore parse errors, start fresh
    }
    return { version: 1, nodes: {} };
  }

  function saveStore(store) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
  }

  function normalizePath(p) {
    if (typeof p !== 'string') {
      throw new Error('路径必须是字符串');
    }
    if (p.indexOf('\\') !== -1) {
      throw new Error('路径不能包含反斜杠');
    }
    if (p === '/') {
      return '/';
    }
    if (p[0] !== '/') {
      throw new Error('只接受绝对路径');
    }
    if (p.length > 1 && p[p.length - 1] === '/') {
      throw new Error('非根路径不能有尾斜杠');
    }
    var segments = p.slice(1).split('/');
    for (var i = 0; i < segments.length; i++) {
      var seg = segments[i];
      if (seg === '' || seg === '.' || seg === '..') {
        throw new Error('路径包含非法段: ' + seg);
      }
    }
    return '/' + segments.join('/');
  }

  function parentPath(p) {
    if (p === '/') return null;
    var idx = p.lastIndexOf('/');
    if (idx <= 0) return '/';
    return p.slice(0, idx);
  }

  function baseName(p) {
    if (p === '/') return '';
    var idx = p.lastIndexOf('/');
    return p.slice(idx + 1);
  }

  function nodeExists(store, p) {
    return Object.prototype.hasOwnProperty.call(store.nodes, p);
  }

  function getNode(store, p) {
    return store.nodes[p];
  }

  function isDirectory(store, p) {
    if (p === '/') return true;
    var n = getNode(store, p);
    return !!(n && n.type === 'directory');
  }

  function isFile(store, p) {
    var n = getNode(store, p);
    return n && n.type === 'file';
  }

  function list(p) {
    p = normalizePath(p);
    var store = loadStore();
    if (p !== '/' && !isDirectory(store, p)) {
      throw new Error('路径不存在或不是目录: ' + p);
    }
    var prefix = p === '/' ? '/' : p + '/';
    var results = [];
    Object.keys(store.nodes).forEach(function (key) {
      if (key === p) return;
      if (key.indexOf(prefix) !== 0) return;
      var rest = key.slice(prefix.length);
      if (rest.indexOf('/') !== -1) return;
      var node = store.nodes[key];
      results.push({ name: rest, path: key, type: node.type });
    });
    results.sort(function (a, b) { return a.name < b.name ? -1 : a.name > b.name ? 1 : 0; });
    return results;
  }

  function mkdir(p) {
    p = normalizePath(p);
    if (p === '/') {
      throw new Error('根目录已存在');
    }
    var store = loadStore();
    if (nodeExists(store, p)) {
      throw new Error('路径已存在: ' + p);
    }
    var parent = parentPath(p);
    if (!isDirectory(store, parent)) {
      throw new Error('父目录不存在: ' + parent);
    }
    store.nodes[p] = { type: 'directory' };
    saveStore(store);
  }

  function writeFile(p, content) {
    p = normalizePath(p);
    if (p === '/') {
      throw new Error('根目录不能写成文件');
    }
    if (typeof content !== 'string') {
      throw new Error('内容必须是字符串');
    }
    var store = loadStore();
    if (isDirectory(store, p)) {
      throw new Error('路径是目录，不能写成文件: ' + p);
    }
    var parent = parentPath(p);
    if (!isDirectory(store, parent)) {
      throw new Error('父目录不存在: ' + parent);
    }
    store.nodes[p] = { type: 'file', content: content };
    saveStore(store);
  }

  function readFile(p) {
    p = normalizePath(p);
    var store = loadStore();
    if (!isFile(store, p)) {
      throw new Error('文件不存在或不是文件: ' + p);
    }
    return store.nodes[p].content;
  }

  function remove(p) {
    p = normalizePath(p);
    if (p === '/') {
      throw new Error('不能删除根目录');
    }
    var store = loadStore();
    if (!nodeExists(store, p)) {
      throw new Error('路径不存在: ' + p);
    }
    if (isDirectory(store, p)) {
      var prefix = p + '/';
      var hasChildren = false;
      Object.keys(store.nodes).forEach(function (key) {
        if (key.indexOf(prefix) === 0) hasChildren = true;
      });
      if (hasChildren) {
        throw new Error('目录非空，不能删除: ' + p);
      }
    }
    delete store.nodes[p];
    saveStore(store);
  }

  function move(source, destination) {
    source = normalizePath(source);
    destination = normalizePath(destination);
    if (source === '/') {
      throw new Error('不能移动根目录');
    }
    var store = loadStore();
    if (!nodeExists(store, source)) {
      throw new Error('源路径不存在: ' + source);
    }
    var destParent = parentPath(destination);
    if (!isDirectory(store, destParent)) {
      throw new Error('目标父目录不存在或不是目录: ' + destParent);
    }
    if (nodeExists(store, destination)) {
      throw new Error('目标已存在，不能覆盖: ' + destination);
    }
    if (destination === source) {
      throw new Error('源和目标相同');
    }
    var srcPrefix = source + '/';
    var destPrefix = destination + '/';
    if (destination === source || destination.indexOf(srcPrefix) === 0) {
      throw new Error('不能移入自身或子孙目录');
    }
    var keys = Object.keys(store.nodes);
    var moved = {};
    var newNodes = {};
    for (var k in store.nodes) {
      if (k === source || k.indexOf(srcPrefix) === 0) {
        var newPath = destination + k.slice(source.length);
        moved[k] = newPath;
        newNodes[newPath] = store.nodes[k];
      } else {
        newNodes[k] = store.nodes[k];
      }
    }
    store.nodes = newNodes;
    saveStore(store);
  }

  global.Desktop = global.Desktop || {};
  global.Desktop.fs = {
    list: list,
    mkdir: mkdir,
    writeFile: writeFile,
    readFile: readFile,
    remove: remove,
    move: move
  };
})(window);
