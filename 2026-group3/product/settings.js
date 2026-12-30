(function () {
  'use strict';

  var STORAGE_KEY = 'desktop-settings';

  function loadSettings() {
    try {
      var raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      var data = JSON.parse(raw);
      if (!data || typeof data !== 'object') return null;
      return data;
    } catch (e) {
      return null;
    }
  }

  function saveSettings(theme, wallpaper) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({
        theme: theme,
        wallpaper: wallpaper
      }));
    } catch (e) {
      // ignore storage errors
    }
  }

  function applySettings(theme, wallpaper) {
    var desktop = document.querySelector('[data-testid="desktop"]');
    if (!desktop) return;
    desktop.setAttribute('data-theme', theme);
    desktop.setAttribute('data-wallpaper', wallpaper);
    var themeSelect = document.getElementById('theme-select');
    var wallpaperSelect = document.getElementById('wallpaper-select');
    if (themeSelect) themeSelect.value = theme;
    if (wallpaperSelect) wallpaperSelect.value = wallpaper;
  }

  function init() {
    var saved = loadSettings();
    var theme = (saved && saved.theme === 'dark') ? 'dark' : 'light';
    var wallpaper = (saved && saved.wallpaper === 'sunset') ? 'sunset' : 'blue';
    applySettings(theme, wallpaper);

    var toggle = document.getElementById('settings-toggle');
    var panel = document.getElementById('settings-panel');
    var themeSelect = document.getElementById('theme-select');
    var wallpaperSelect = document.getElementById('wallpaper-select');

    if (toggle && panel) {
      toggle.addEventListener('click', function () {
        panel.classList.toggle('hidden');
      });
    }

    if (themeSelect) {
      themeSelect.addEventListener('change', function () {
        theme = themeSelect.value;
        applySettings(theme, wallpaper);
        saveSettings(theme, wallpaper);
      });
    }

    if (wallpaperSelect) {
      wallpaperSelect.addEventListener('change', function () {
        wallpaper = wallpaperSelect.value;
        applySettings(theme, wallpaper);
        saveSettings(theme, wallpaper);
      });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
