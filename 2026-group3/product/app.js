(function () {
  'use strict';

  var POSITIONS = {
    notes: { x: 150, y: 120 },
    files: { x: 360, y: 240 },
    terminal: { x: 100, y: 180 },
    calculator: { x: 520, y: 180 }
  };

  function initPositions() {
    Object.keys(POSITIONS).forEach(function (appId) {
      var win = document.querySelector(
        '.app-window[data-app-id="' + appId + '"]'
      );
      if (!win) return;
      win.style.left = POSITIONS[appId].x + 'px';
      win.style.top = POSITIONS[appId].y + 'px';
    });
  }

  function bindLaunchers() {
    var launchers = document.querySelectorAll('[data-testid="app-launcher"]');
    launchers.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var appId = btn.getAttribute('data-app-id');
        window.Desktop.windows.open(appId);
      });
    });
  }

  function bindCloseButtons() {
    var closes = document.querySelectorAll('[data-testid="window-close"]');
    closes.forEach(function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var win = btn.closest('.app-window');
        if (!win) return;
        window.Desktop.windows.close(win.getAttribute('data-app-id'));
      });
    });
  }

  function bindMinimizeButtons() {
    var mins = document.querySelectorAll('[data-testid="window-minimize"]');
    mins.forEach(function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var win = btn.closest('.app-window');
        if (!win) return;
        window.Desktop.windows.minimize(win.getAttribute('data-app-id'));
      });
    });
  }

  function bindRestoreButtons() {
    var restores = document.querySelectorAll('[data-testid="window-restore"]');
    restores.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var appId = btn.getAttribute('data-app-id');
        window.Desktop.windows.restore(appId);
      });
    });
  }

  function bindTitlebarFocus() {
    var titlebars = document.querySelectorAll('[data-testid="window-titlebar"]');
    titlebars.forEach(function (bar) {
      bar.addEventListener('mousedown', function () {
        var win = bar.closest('.app-window');
        if (!win) return;
        window.Desktop.windows.focus(win.getAttribute('data-app-id'));
      });
    });
  }

  function clampToDesktop(win) {
    var desktop = document.querySelector('[data-testid="desktop"]');
    var taskbar = document.querySelector('[data-testid="taskbar"]');
    if (!desktop) return;
    var dRect = desktop.getBoundingClientRect();
    var tRect = taskbar ? taskbar.getBoundingClientRect() : { height: 0 };
    var availW = dRect.width;
    var availH = dRect.height - tRect.height;
    var w = win.offsetWidth;
    var h = win.offsetHeight;
    var left = win.offsetLeft;
    var top = win.offsetTop;
    if (left < 0) left = 0;
    if (top < 0) top = 0;
    if (left + w > availW) left = Math.max(0, availW - w);
    if (top + h > availH) top = Math.max(0, availH - h);
    win.style.left = left + 'px';
    win.style.top = top + 'px';
  }

  function bindDrag() {
    var titlebars = document.querySelectorAll('[data-testid="window-titlebar"]');
    titlebars.forEach(function (bar) {
      bar.addEventListener('mousedown', function (e) {
        if (e.target.closest('.titlebar-buttons')) return;
        var win = bar.closest('.app-window');
        if (!win) return;
        var startX = e.clientX;
        var startY = e.clientY;
        var startLeft = win.offsetLeft;
        var startTop = win.offsetTop;

        function onMove(ev) {
          var newLeft = startLeft + ev.clientX - startX;
          var newTop = startTop + ev.clientY - startY;
          win.style.left = newLeft + 'px';
          win.style.top = newTop + 'px';
          clampToDesktop(win);
        }
        function onUp() {
          document.removeEventListener('mousemove', onMove);
          document.removeEventListener('mouseup', onUp);
        }
        document.addEventListener('mousemove', onMove);
        document.addEventListener('mouseup', onUp);
      });
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initPositions();
    bindLaunchers();
    bindCloseButtons();
    bindMinimizeButtons();
    bindRestoreButtons();
    bindTitlebarFocus();
    bindDrag();
  });
})();
