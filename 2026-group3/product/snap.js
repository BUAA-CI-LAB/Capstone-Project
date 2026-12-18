(function (global) {
  'use strict';

  var snapState = {};

  function findWindow(appId) {
    return document.querySelector(
      '.app-window[data-app-id="' + appId + '"]'
    );
  }

  function availableArea() {
    var desktop = document.querySelector('[data-testid="desktop"]');
    var taskbar = document.querySelector('[data-testid="taskbar"]');
    var dRect = desktop.getBoundingClientRect();
    var tRect = taskbar ? taskbar.getBoundingClientRect() : { height: 0 };
    return {
      width: dRect.width,
      height: dRect.height - tRect.height
    };
  }

  function saveBackup(appId) {
    var win = findWindow(appId);
    if (!win) return;
    if (!snapState[appId]) {
      snapState[appId] = {
        x: win.offsetLeft,
        y: win.offsetTop,
        w: win.offsetWidth,
        h: win.offsetHeight
      };
    }
  }

  function snap(appId, side) {
    var win = findWindow(appId);
    if (!win) return;
    saveBackup(appId);
    var area = availableArea();
    var halfW = Math.floor(area.width / 2);
    if (side === 'left') {
      win.style.left = '0px';
      win.style.width = halfW + 'px';
    } else {
      win.style.left = halfW + 'px';
      win.style.width = (area.width - halfW) + 'px';
    }
    win.style.top = '0px';
    win.style.height = area.height + 'px';
    win.classList.add('snapped');
    win.setAttribute('data-snap-side', side);
  }

  function unsnap(appId) {
    var win = findWindow(appId);
    if (!win) return;
    var backup = snapState[appId];
    if (backup) {
      win.style.left = backup.x + 'px';
      win.style.top = backup.y + 'px';
      win.style.width = backup.w + 'px';
      win.style.height = backup.h + 'px';
    }
    win.classList.remove('snapped');
    win.removeAttribute('data-snap-side');
    delete snapState[appId];
  }

  function bindSnapButtons() {
    var lefts = document.querySelectorAll('[data-testid="window-snap-left"]');
    lefts.forEach(function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var win = btn.closest('.app-window');
        if (!win) return;
        snap(win.getAttribute('data-app-id'), 'left');
      });
    });
    var rights = document.querySelectorAll('[data-testid="window-snap-right"]');
    rights.forEach(function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var win = btn.closest('.app-window');
        if (!win) return;
        snap(win.getAttribute('data-app-id'), 'right');
      });
    });
    var unsnaps = document.querySelectorAll('[data-testid="window-unsnap"]');
    unsnaps.forEach(function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var win = btn.closest('.app-window');
        if (!win) return;
        unsnap(win.getAttribute('data-app-id'));
      });
    });
  }

  global.Desktop = global.Desktop || {};
  global.Desktop.windows = global.Desktop.windows || {};
  global.Desktop.windows.snap = snap;
  global.Desktop.windows.unsnap = unsnap;

  document.addEventListener('DOMContentLoaded', bindSnapButtons);
})(window);
