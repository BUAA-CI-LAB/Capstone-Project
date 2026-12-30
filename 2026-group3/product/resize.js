(function () {
  'use strict';

  var MIN_W = 320;
  var MIN_H = 200;

  function bindResize() {
    var handles = document.querySelectorAll('[data-testid="window-resize-handle"]');
    handles.forEach(function (handle) {
      handle.addEventListener('mousedown', function (e) {
        e.preventDefault();
        e.stopPropagation();
        var win = handle.closest('.app-window');
        if (!win) return;
        var startX = e.clientX;
        var startY = e.clientY;
        var startW = win.offsetWidth;
        var startH = win.offsetHeight;

        function onMove(ev) {
          var newW = Math.max(MIN_W, startW + ev.clientX - startX);
          var newH = Math.max(MIN_H, startH + ev.clientY - startY);
          win.style.width = newW + 'px';
          win.style.height = newH + 'px';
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

  document.addEventListener('DOMContentLoaded', bindResize);
})();
