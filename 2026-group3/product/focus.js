(function () {
  const COUNT_KEY = 'studyos.focusCount';
  const DURATIONS = { work: 25 * 60 * 1000, break: 5 * 60 * 1000 };

  let mode = 'work';
  let running = false;
  let deadline = 0;
  let remaining = DURATIONS.work;
  let timerId = null;
  let count = 0;

  function loadCount() {
    try {
      const v = parseInt(localStorage.getItem(COUNT_KEY), 10);
      count = Number.isFinite(v) && v >= 0 ? v : 0;
    } catch (e) {
      count = 0;
    }
  }

  function saveCount() {
    try {
      localStorage.setItem(COUNT_KEY, String(count));
    } catch (e) {}
  }

  function format(ms) {
    const total = Math.max(0, Math.ceil(ms / 1000));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
  }

  function build() {
    const desktop = document.querySelector('[data-testid="desktop"]');
    if (!desktop) return;

    const panel = document.createElement('div');
    panel.className = 'focus-panel';
    panel.setAttribute('data-testid', 'focus-panel');

    const select = document.createElement('select');
    select.setAttribute('data-testid', 'focus-mode');
    const optWork = document.createElement('option');
    optWork.value = 'work';
    optWork.textContent = '专注';
    const optBreak = document.createElement('option');
    optBreak.value = 'break';
    optBreak.textContent = '休息';
    select.appendChild(optWork);
    select.appendChild(optBreak);

    const time = document.createElement('div');
    time.className = 'focus-time';
    time.setAttribute('data-testid', 'focus-time');
    time.textContent = '25:00';

    const start = document.createElement('button');
    start.textContent = '开始';
    start.setAttribute('data-testid', 'focus-start');

    const pause = document.createElement('button');
    pause.textContent = '暂停';
    pause.setAttribute('data-testid', 'focus-pause');

    const reset = document.createElement('button');
    reset.textContent = '重置';
    reset.setAttribute('data-testid', 'focus-reset');

    const countEl = document.createElement('div');
    countEl.className = 'focus-count';
    countEl.setAttribute('data-testid', 'focus-count');
    countEl.textContent = '0';

    panel.appendChild(select);
    panel.appendChild(time);
    panel.appendChild(start);
    panel.appendChild(pause);
    panel.appendChild(reset);
    panel.appendChild(countEl);
    desktop.appendChild(panel);

    function renderTime() {
      time.textContent = format(remaining);
    }

    function renderCount() {
      countEl.textContent = String(count);
    }

    function tick() {
      if (!running) return;
      remaining = deadline - Date.now();
      if (remaining <= 0) {
        remaining = 0;
        running = false;
        if (timerId) {
          clearInterval(timerId);
          timerId = null;
        }
        if (mode === 'work') {
          count += 1;
          saveCount();
          renderCount();
        }
        renderTime();
        return;
      }
      renderTime();
    }

    function startRun() {
      if (running) return;
      running = true;
      deadline = Date.now() + remaining;
      if (timerId) clearInterval(timerId);
      timerId = setInterval(tick, 250);
      tick();
    }

    function pauseRun() {
      if (!running) return;
      running = false;
      remaining = Math.max(0, deadline - Date.now());
      if (timerId) {
        clearInterval(timerId);
        timerId = null;
      }
      renderTime();
    }

    function resetRun() {
      running = false;
      if (timerId) {
        clearInterval(timerId);
        timerId = null;
      }
      remaining = DURATIONS[mode];
      renderTime();
    }

    select.addEventListener('change', function () {
      mode = select.value === 'break' ? 'break' : 'work';
      resetRun();
    });

    start.addEventListener('click', startRun);
    pause.addEventListener('click', pauseRun);
    reset.addEventListener('click', resetRun);

    loadCount();
    renderCount();
    renderTime();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', build);
  } else {
    build();
  }
})();
