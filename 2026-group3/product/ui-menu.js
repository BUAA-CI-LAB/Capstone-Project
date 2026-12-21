(function () {
  const toggle = document.querySelector('[data-testid="launcher-menu-toggle"]');
  const menu = document.querySelector('[data-testid="launcher-menu"]');
  if (!toggle || !menu) return;

  function isOpen() {
    return !menu.classList.contains('hidden');
  }

  function setOpen(open) {
    if (open) {
      menu.classList.remove('hidden');
    } else {
      menu.classList.add('hidden');
    }
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  toggle.addEventListener('click', function (e) {
    e.stopPropagation();
    setOpen(!isOpen());
  });

  menu.querySelectorAll('[data-testid="launcher-menu-item"]').forEach(function (item) {
    item.addEventListener('click', function () {
      const appId = item.getAttribute('data-app-id');
      if (appId && window.Desktop && window.Desktop.windows) {
        window.Desktop.windows.open(appId);
      }
      setOpen(false);
    });
  });

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && isOpen()) {
      setOpen(false);
    }
  });

  document.addEventListener('click', function (e) {
    if (isOpen() && !menu.contains(e.target) && e.target !== toggle) {
      setOpen(false);
    }
  });
})();

(function (global) {
  'use strict';
  var KEY = 'studyos.workspace';
  var APPS = ['notes', 'files', 'terminal', 'calculator'];

  function win(id) {
    return document.querySelector('.app-window[data-app-id="' + id + '"]');
  }

  function area() {
    var d = document.querySelector('[data-testid="desktop"]');
    var t = document.querySelector('[data-testid="taskbar"]');
    var dh = d ? d.getBoundingClientRect().height : window.innerHeight;
    var th = t ? t.getBoundingClientRect().height : 0;
    return { w: d ? d.getBoundingClientRect().width : window.innerWidth, h: dh - th };
  }

  function clamp(w, h, a) {
    w = Math.max(320, Math.min(w, a.w));
    h = Math.max(200, Math.min(h, a.h));
    return { w: w, h: h };
  }

  function capture() {
    var list = [];
    var a = area();
    APPS.forEach(function (id) {
      var el = win(id);
      if (!el) return;
      if (el.classList.contains('hidden') && !el.classList.contains('minimized')) return;
      var side = el.getAttribute('data-snap-side');
      var item = { id: id, minimized: el.classList.contains('minimized') };
      if (side) {
        item.side = side;
      } else {
        var c = clamp(el.offsetWidth, el.offsetHeight, a);
        item.x = Math.max(0, Math.min(el.offsetLeft, a.w - c.w));
        item.y = Math.max(0, Math.min(el.offsetTop, a.h - c.h));
        item.width = c.w;
        item.height = c.h;
      }
      list.push(item);
    });
    list.sort(function (p, q) {
      var zp = parseInt(win(p.id).style.zIndex || '0', 10);
      var zq = parseInt(win(q.id).style.zIndex || '0', 10);
      return zp - zq;
    });
    var pathEl = document.querySelector('#notes-path');
    return { windows: list, notePath: pathEl ? pathEl.value : '' };
  }

  function restore() {
    var raw;
    try { raw = localStorage.getItem(KEY); } catch (e) { return; }
    if (!raw) return;
    var data;
    try { data = JSON.parse(raw); } catch (e) { return; }
    if (!data || !data.windows) return;
    var a = area();
    data.windows.forEach(function (item) {
      var el = win(item.id);
      if (!el) return;
      if (item.side) {
        el.classList.remove('hidden', 'minimized');
        global.Desktop.windows.snap(item.id, item.side);
      } else {
        var c = clamp(item.width || 480, item.height || 320, a);
        el.style.left = Math.max(0, Math.min(item.x || 40, a.w - c.w)) + 'px';
        el.style.top = Math.max(0, Math.min(item.y || 40, a.h - c.h)) + 'px';
        el.style.width = c.w + 'px';
        el.style.height = c.h + 'px';
        if (item.minimized) {
          el.classList.remove('hidden');
          global.Desktop.windows.minimize(item.id);
        } else {
          el.classList.remove('hidden', 'minimized');
        }
      }
    });
    if (data.notePath) {
      try {
        var text = global.Desktop.fs.readFile(data.notePath);
        var pathEl = document.querySelector('#notes-path');
        var editor = document.querySelector('#notes-editor');
        if (pathEl) pathEl.value = data.notePath;
        if (editor) editor.value = text;
      } catch (e) {}
    }
  }

  global.Desktop = global.Desktop || {};
  global.Desktop.workspace = { capture: capture };

  document.addEventListener('DOMContentLoaded', function () {
    setTimeout(restore, 0);
  });
  window.addEventListener('pagehide', function () {
    if (window.__studyosImporting) return;
    try { localStorage.setItem(KEY, JSON.stringify(capture())); } catch (e) {}
  });
})(window);
