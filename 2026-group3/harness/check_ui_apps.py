"""S02-B: real app interaction, visual geometry and contrast at two viewports."""
import math
import re
import uuid

from .check_ui_shell import (
    APPS, assert_no_horizontal_overflow, choose_theme, launcher, main,
)
from .check_two_windows import window
from .check_window_snap import usable_area, snapped_box, wait_box
from .check_files_notes import item
from .check_filesystem import api, equal
from .check_terminal_calculator import TerminalUI, numeric_result


def rgba(value):
    match = re.fullmatch(r'rgba?\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*(\d+(?:\.\d+)?))?\s*\)', value)
    if not match:
        raise AssertionError('控件使用可核验的 sRGB 实色: ' + value)
    red, green, blue = (float(v) / 255 for v in match.groups()[:3])
    return (red, green, blue, float(match.group(4) or 1))


def composite(fg, bg):
    alpha = fg[3] + bg[3] * (1 - fg[3])
    if not alpha:
        return (0, 0, 0, 0)
    rgb = tuple((fg[i] * fg[3] + bg[i] * bg[3] * (1 - fg[3])) / alpha for i in range(3))
    return (*rgb, alpha)


def contrast_ratio(foreground, background):
    def luminance(color):
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in color[:3]]
        return sum(v * weight for v, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    first = luminance(composite(foreground, background))
    second = luminance(background)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def control_contrast(locator, label):
    sample = locator.evaluate('''el => {
        const computed = getComputedStyle(el);
        const layers = [];
        for (let node = el; node; node = node.parentElement) {
            const style = getComputedStyle(node);
            layers.push({color: style.backgroundColor, image: style.backgroundImage});
        }
        return {foreground: computed.color, layers};
    }''')
    bg = (0, 0, 0, 0)
    # The control can inherit a solid surface. Stop once the visible background
    # is opaque; decorative gradients farther below do not affect its contrast.
    for layer in sample['layers']:
        if layer['image'] != 'none':
            raise AssertionError(label + ' 文本控件背景应为可测量的实色')
        bg = composite(bg, rgba(layer['color']))
        if math.isclose(bg[3], 1.0):
            break
    if bg[3] < 0.999:
        raise AssertionError(label + ' 未找到不透明的控件背景')
    ratio = contrast_ratio(rgba(sample['foreground']), bg)
    if ratio < 4.5:
        raise AssertionError(f'{label} 文字对比度 {ratio:.2f}:1 低于 4.5:1')
    return round(ratio, 3)


def keypad_geometry(boxes):
    """Check actual row/column arrangement, not a CSS declaration."""
    if not all(boxes):
        raise AssertionError('计算器按键不可见')
    rows = []
    for box in sorted(boxes, key=lambda b: (b['y'], b['x'])):
        if box['width'] < 28 or box['height'] < 24:
            raise AssertionError(f'计算器按键过小: {box}')
        if not rows or abs(box['y'] - rows[-1][0]['y']) > 3:
            rows.append([box])
        else:
            rows[-1].append(box)
    counts = [len(row) for row in rows]
    if len(rows) < 4 or max(counts, default=0) not in (4, 5) or any(count > 5 for count in counts):
        raise AssertionError(f'计算器按键须采用4至5列、至少4行，实际每行按键数: {counts}')
    for i, first in enumerate(boxes):
        for second in boxes[i + 1:]:
            overlap_x = min(first['x'] + first['width'], second['x'] + second['width']) - max(first['x'], second['x'])
            overlap_y = min(first['y'] + first['height'], second['y'] + second['height']) - max(first['y'], second['y'])
            if overlap_x > 1 and overlap_y > 1:
                raise AssertionError('计算器按键相互重叠')
    return counts


def notes_layout(target):
    body = target.locator('.window-body')
    editor = target.get_by_test_id('notes-editor')
    b, e = body.bounding_box(), editor.bounding_box()
    visible_height = min(b['y'] + b['height'], e['y'] + e['height']) - max(b['y'], e['y'])
    if e['width'] < 0.7 * b['width'] or visible_height < 120:
        raise AssertionError(f'记事本编辑区太小: width={e["width"]:.0f}, visible_height={visible_height:.0f}, body_width={b["width"]:.0f}')
    return {'width': e['width'], 'visible_height': visible_height, 'body_width': b['width']}


def files_layout(target):
    body = target.locator('.window-body')
    controls = [target.get_by_test_id('files-' + name) for name in
                ('path', 'go', 'parent', 'name', 'new-directory', 'new-file', 'refresh', 'delete')]
    boxes = [control.bounding_box() for control in controls]
    b = body.bounding_box()
    for i, first in enumerate(boxes):
        if not first or first['x'] < b['x'] - 2 or first['x'] + first['width'] > b['x'] + b['width'] + 2:
            raise AssertionError('文件管理器工具栏控件超出内容区')
        for second in boxes[:i]:
            if (min(first['x'] + first['width'], second['x'] + second['width']) - max(first['x'], second['x']) > 1
                    and min(first['y'] + first['height'], second['y'] + second['height']) - max(first['y'], second['y']) > 1):
                raise AssertionError('文件管理器工具栏控件相互重叠')
    return boxes


def inspect_app(page, app, theme, record, output):
    from playwright.sync_api import expect
    launcher(page, app).click()
    target = window(page, app)
    expect(target).to_be_visible()
    body = target.locator('.window-body')
    metrics = {'horizontal': assert_no_horizontal_overflow(body, app + ' 内容区')}
    if app == 'notes':
        metrics['editor'] = notes_layout(target)
        selectors = ('notes-editor', 'notes-path', 'notes-save')
    elif app == 'files':
        metrics['toolbar'] = files_layout(target)
        selectors = ('files-path', 'files-name', 'files-new-file')
    elif app == 'terminal':
        family = target.get_by_test_id('terminal-output').evaluate('el => getComputedStyle(el).fontFamily')
        if 'monospace' not in family.lower():
            raise AssertionError('终端输出应使用等宽字体族')
        metrics['terminal_font'] = family
        selectors = ('terminal-input', 'terminal-run')
    else:
        keys = target.get_by_test_id('calculator-key')
        expect(keys).to_have_count(17)  # Existing key set remains available.
        metrics['keypad_rows'] = keypad_geometry([key.bounding_box() for key in keys.all()])
        selectors = ('calculator-expression', 'calculator-equals', 'calculator-clear')
        metrics['key_contrast'] = min(control_contrast(key, '计算器按键') for key in keys.all())
    metrics['contrast'] = {name: control_contrast(target.get_by_test_id(name), name) for name in selectors}
    record['layouts'][theme + ':' + app] = metrics
    page.screenshot(path=str(output / f'app-{theme}-{app}.png'))
    target.get_by_test_id('window-close').click()
    expect(target).to_be_hidden()


def exercise(page, record, output):
    from playwright.sync_api import expect
    record.update(layouts={}, ui_actions=[], terminal_commands=[], api_calls=[], error_feedback=[])
    for theme in ('light', 'dark'):
        choose_theme(page, theme)
        for app in APPS:
            record['current_step'] = f'layout:{theme}:{app}'
            inspect_app(page, app, theme, record, output)
    record['checks'].append('four_app_layouts_light_dark_and_control_contrast')

    record['current_step'] = 'calculator_keypad_real_input'
    launcher(page, 'calculator').click()
    calc = window(page, 'calculator')
    calc.get_by_test_id('calculator-clear').click()
    for value in ('7', '+', '5'):
        calc.locator(f'[data-testid="calculator-key"][data-value="{value}"]').click()
    calc.get_by_test_id('calculator-equals').click()
    expect(calc.get_by_test_id('calculator-result')).to_have_attribute('data-state', 'ok')
    record['calculator_result'] = numeric_result(calc.get_by_test_id('calculator-result').text_content(), 12)
    page.screenshot(path=str(output / 'app-calculator-result.png'))
    calc.get_by_test_id('window-close').click()
    record['checks'].append('calculator_key_clicks_produce_12')

    record['current_step'] = 'split_files_notes_real_workflow'
    area = usable_area(page.get_by_test_id('desktop').bounding_box(), page.get_by_test_id('taskbar').bounding_box())
    files, notes = window(page, 'files'), window(page, 'notes')
    launcher(page, 'files').click()
    files.get_by_test_id('window-snap-right').click()
    wait_box(page, 'files', snapped_box(area, 'right'))
    filename = '学习计划-' + uuid.uuid4().hex[:8] + '.txt'
    text = 'StudyOS 学习计划\n阅读课程资料\n整理笔记与复习要点\n'
    files.get_by_test_id('files-name').fill(filename)
    files.get_by_test_id('files-new-file').click()
    expect(item(files, filename)).to_be_visible()
    item(files, filename).dblclick()
    expect(notes).to_be_visible()
    notes.get_by_test_id('window-snap-left').click()
    wait_box(page, 'notes', snapped_box(area, 'left'))
    notes.get_by_test_id('notes-editor').fill(text)
    notes.get_by_test_id('notes-save').click()
    expect(notes.get_by_test_id('notes-status')).to_have_attribute('data-state', 'ok')
    equal(api(page, record, 'readFile', '/' + filename), text, '真实记事本保存')
    for app in ('files', 'notes'):
        assert_no_horizontal_overflow(window(page, app).locator('.window-body'), app + ' 贴靠内容区')
    notes_layout(notes)
    files_layout(files)
    page.screenshot(path=str(output / 'app-split-files-notes.png'))
    launcher(page, 'terminal').click()
    terminal = TerminalUI(page, record)
    equal(terminal.command('cat /' + filename), text, '终端读取真实笔记')
    page.screenshot(path=str(output / 'app-shared-file-terminal.png'))
    record['checks'].append('split_ui_saves_shared_file_and_terminal_reads_it')


if __name__ == '__main__':
    raise SystemExit(main(exercise))
