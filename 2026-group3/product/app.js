(function () {
  "use strict";

  var launcher = document.getElementById("app-launcher");
  var win = document.getElementById("app-window");
  var titlebar = document.getElementById("window-titlebar");
  var closeBtn = document.getElementById("window-close");

  // 启动：单例，已存在则不重复创建
  launcher.addEventListener("click", function () {
    win.classList.remove("hidden");
  });

  // 关闭
  closeBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    win.classList.add("hidden");
  });

  // 拖动
  var dragging = false;
  var offsetX = 0;
  var offsetY = 0;

  titlebar.addEventListener("mousedown", function (e) {
    if (e.target === closeBtn) return;
    dragging = true;
    var rect = win.getBoundingClientRect();
    offsetX = e.clientX - rect.left;
    offsetY = e.clientY - rect.top;
    e.preventDefault();
  });

  document.addEventListener("mousemove", function (e) {
    if (!dragging) return;
    var x = e.clientX - offsetX;
    var y = e.clientY - offsetY;
    win.style.left = x + "px";
    win.style.top = y + "px";
  });

  document.addEventListener("mouseup", function () {
    dragging = false;
  });
})();
