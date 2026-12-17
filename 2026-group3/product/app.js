(function () {
  'use strict';

  var POSITIONS = {
    notes: { x: 150, y: 120 },
    files: { x: 360, y: 240 }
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

  function bindDrag() {
    var titlebars = document.querySelectorAll('[data-testid="window-titlebar"]');
    titlebars.forEach(function (bar) {
      bar.addEventListener('mousedown', function (e) {
        if (e.target.closest('[data-testid="window-close"]')) return;
        if (e.target.closest('[data-testid="window-minimize"]')) return;
        var win = bar.closest('.app-window');
        if (!win) return;
        var startX = e.clientX;
        var startY = e.clientY;
        var startLeft = win.offsetLeft;
        var startTop = win.offsetTop;

        function onMove(ev) {
          win.style.left = (startLeft + ev.clientX - startX) + 'px';
          win.style.top = (startTop + ev.clientY - startY) + 'px';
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
