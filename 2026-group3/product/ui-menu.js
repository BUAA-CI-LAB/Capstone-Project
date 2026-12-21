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
