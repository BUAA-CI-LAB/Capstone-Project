(function () {
  const KEY = 'studyos.todos';

  function load() {
    try {
      const raw = localStorage.getItem(KEY);
      const data = raw ? JSON.parse(raw) : [];
      return Array.isArray(data) ? data : [];
    } catch (e) {
      return [];
    }
  }

  function save(items) {
    localStorage.setItem(KEY, JSON.stringify(items));
  }

  function uid() {
    return 'todo-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  }

  function build() {
    const desktop = document.querySelector('[data-testid="desktop"]');
    if (!desktop) return;

    const panel = document.createElement('div');
    panel.className = 'todo-panel';
    panel.setAttribute('data-testid', 'todo-panel');

    const title = document.createElement('input');
    title.type = 'text';
    title.placeholder = '任务标题';
    title.setAttribute('data-testid', 'todo-title');

    const date = document.createElement('input');
    date.type = 'date';
    date.setAttribute('data-testid', 'todo-date');

    const add = document.createElement('button');
    add.textContent = '添加';
    add.setAttribute('data-testid', 'todo-add');

    const list = document.createElement('ul');
    list.className = 'todo-list';
    list.setAttribute('data-testid', 'todo-list');

    const form = document.createElement('div');
    form.className = 'todo-form';
    form.appendChild(title);
    form.appendChild(date);
    form.appendChild(add);

    panel.appendChild(form);
    panel.appendChild(list);
    desktop.appendChild(panel);

    function render() {
      const items = load();
      list.textContent = '';
      items.forEach(function (item) {
        const li = document.createElement('li');
        li.className = 'todo-item';
        li.setAttribute('data-testid', 'todo-item');

        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = !!item.done;
        cb.setAttribute('data-testid', 'todo-done');
        cb.addEventListener('change', function () {
          const all = load();
          const target = all.find(function (x) { return x.id === item.id; });
          if (target) {
            target.done = cb.checked;
            save(all);
            render();
          }
        });

        const span = document.createElement('span');
        span.className = 'todo-text';
        span.textContent = item.title;
        if (item.date) {
          const d = document.createElement('span');
          d.className = 'todo-date';
          d.textContent = item.date;
          span.appendChild(d);
        }

        const del = document.createElement('button');
        del.textContent = '删除';
        del.setAttribute('data-testid', 'todo-delete');
        del.addEventListener('click', function () {
          const all = load().filter(function (x) { return x.id !== item.id; });
          save(all);
          render();
        });

        li.appendChild(cb);
        li.appendChild(span);
        li.appendChild(del);
        list.appendChild(li);
      });
    }

    add.addEventListener('click', function () {
      const t = title.value.trim();
      if (!t) return;
      const items = load();
      items.push({ id: uid(), title: t, date: date.value || '', done: false });
      save(items);
      title.value = '';
      date.value = '';
      render();
    });

    render();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', build);
  } else {
    build();
  }
})();
