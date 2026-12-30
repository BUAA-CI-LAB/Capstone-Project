(function () {
  'use strict';

  var APPS = ['notes', 'files', 'terminal', 'calculator'];

  function getButton(appId) {
    return document.querySelector(
      '[data-testid="app-launcher"][data-app-id="' + appId + '"]'
    );
  }

  function getState(appId) {
    var win = document.querySelector(
      '.app-window[data-app-id="' + appId + '"]'
    );
    if (!win) return 'closed';
    if (win.classList.contains('hidden')) return 'closed';
    if (win.classList.contains('minimized')) return 'minimized';
    return 'running';
  }

  function syncDock() {
    APPS.forEach(function (appId) {
      var btn = getButton(appId);
      if (!btn) return;
      var state = getState(appId);
      btn.setAttribute('data-window-state', state);
      var indicator = btn.querySelector('[data-testid="dock-indicator"]');
      if (indicator) {
        indicator.classList.toggle('visible', state !== 'closed');
      }
    });
  }

  function bindLaunchers() {
    APPS.forEach(function (appId) {
      var btn = getButton(appId);
      if (!btn) return;
      btn.addEventListener('click', function () {
        window.Desktop.windows.open(appId);
        syncDock();
      });
    });
  }

  function observeWindows() {
    var desktop = document.querySelector('[data-testid="desktop"]');
    if (!desktop || !window.MutationObserver) return;
    var observer = new MutationObserver(syncDock);
    APPS.forEach(function (appId) {
      var win = document.querySelector(
        '.app-window[data-app-id="' + appId + '"]'
      );
      if (win) {
        observer.observe(win, { attributes: true, attributeFilter: ['class'] });
      }
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    bindLaunchers();
    observeWindows();
    syncDock();
  });
})();
