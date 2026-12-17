(function (global) {
  'use strict';

  var BASE_Z = 10;
  var topZ = BASE_Z;

  function findWindow(appId) {
    return document.querySelector(
      '.app-window[data-app-id="' + appId + '"]'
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
    win.classList.remove('hidden');
    focus(appId);
  }

  function close(appId) {
    var win = findWindow(appId);
    if (!win) return;
    win.classList.add('hidden');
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
    isVisible: isVisible
  };
})(window);
