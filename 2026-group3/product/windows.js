(function (global) {
  'use strict';

  var BASE_Z = 10;
  var topZ = BASE_Z;

  function findWindow(appId) {
    return document.querySelector(
      '.app-window[data-app-id="' + appId + '"]'
    );
  }

  function findRestoreBtn(appId) {
    return document.querySelector(
      '[data-testid="window-restore"][data-app-id="' + appId + '"]'
    );
  }

  function focus(appId) {
    var win = findWindow(appId);
    if (!win) return;
    topZ += 1;
    win.style.zIndex = String(topZ);
  }

  function open(appId) {
    var win = findWindow(appId);
    if (!win) return;
    if (win.classList.contains('minimized')) {
      restore(appId);
      return;
    }
    win.classList.remove('hidden');
    focus(appId);
  }

  function close(appId) {
    var win = findWindow(appId);
    if (!win) return;
    win.classList.add('hidden');
    win.classList.remove('minimized');
    var btn = findRestoreBtn(appId);
    if (btn) btn.classList.add('hidden');
  }

  function minimize(appId) {
    var win = findWindow(appId);
    if (!win || win.classList.contains('hidden')) return;
    win.classList.add('minimized');
    var btn = findRestoreBtn(appId);
    if (btn) btn.classList.remove('hidden');
  }

  function restore(appId) {
    var win = findWindow(appId);
    if (!win) return;
    win.classList.remove('minimized');
    win.classList.remove('hidden');
    focus(appId);
    var btn = findRestoreBtn(appId);
    if (btn) btn.classList.add('hidden');
  }

  function isVisible(appId) {
    var win = findWindow(appId);
    return !!win && !win.classList.contains('hidden');
  }

  global.Desktop = global.Desktop || {};
  global.Desktop.windows = {
    open: open,
    close: close,
    focus: focus,
    minimize: minimize,
    restore: restore,
    isVisible: isVisible
  };
})(window);
