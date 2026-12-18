(function () {
  'use strict';

  function tokenize(expr) {
    var tokens = [];
    var i = 0;
    while (i < expr.length) {
      var ch = expr[i];
      if (ch === ' ') { i++; continue; }
      if (/[0-9.]/.test(ch)) {
        var num = '';
        while (i < expr.length && /[0-9.]/.test(expr[i])) {
          num += expr[i];
          i++;
        }
        if ((num.match(/\./g) || []).length > 1) throw new Error('非法数字: ' + num);
        tokens.push({ type: 'num', value: parseFloat(num) });
        continue;
      }
      if ('+-*/()'.indexOf(ch) !== -1) {
        tokens.push({ type: 'op', value: ch });
        i++;
        continue;
      }
      throw new Error('非法字符: ' + ch);
    }
    return tokens;
  }

  function evaluate(tokens) {
    var pos = 0;
    function peek() { return tokens[pos]; }
    function next() { return tokens[pos++]; }

    function parseExpr() {
      var val = parseTerm();
      while (peek() && (peek().value === '+' || peek().value === '-')) {
        var op = next().value;
        var right = parseTerm();
        val = op === '+' ? val + right : val - right;
      }
      return val;
    }

    function parseTerm() {
      var val = parseFactor();
      while (peek() && (peek().value === '*' || peek().value === '/')) {
        var op = next().value;
        var right = parseFactor();
        if (op === '/') {
          if (right === 0) throw new Error('除零错误');
          val = val / right;
        } else {
          val = val * right;
        }
      }
      return val;
    }

    function parseFactor() {
      var t = peek();
      if (!t) throw new Error('表达式不完整');
      if (t.type === 'num') {
        next();
        return t.value;
      }
      if (t.value === '-') {
        next();
        return -parseFactor();
      }
      if (t.value === '+') {
        next();
        return parseFactor();
      }
      if (t.value === '(') {
        next();
        var val = parseExpr();
        var close = next();
        if (!close || close.value !== ')') throw new Error('括号不匹配');
        return val;
      }
      throw new Error('非法表达式');
    }

    var result = parseExpr();
    if (pos < tokens.length) throw new Error('表达式不完整');
    if (typeof result !== 'number' || !isFinite(result)) throw new Error('结果无效');
    return result;
  }

  function calculate(expr) {
    if (!expr || !expr.trim()) throw new Error('空表达式');
    var tokens = tokenize(expr);
    if (tokens.length === 0) throw new Error('空表达式');
    return evaluate(tokens);
  }

  function setResult(state, text) {
    var el = document.getElementById('calculator-result');
    el.setAttribute('data-state', state);
    el.textContent = text;
  }

  document.addEventListener('DOMContentLoaded', function () {
    var exprInput = document.getElementById('calculator-expression');
    var equalsBtn = document.getElementById('calculator-equals');
    var clearBtn = document.getElementById('calculator-clear');
    if (!exprInput || !equalsBtn || !clearBtn) return;

    function doEquals() {
      var expr = exprInput.value;
      try {
        var result = calculate(expr);
        setResult('ok', String(result));
      } catch (e) {
        setResult('error', e.message || String(e));
      }
    }

    function doClear() {
      exprInput.value = '';
      setResult('idle', '');
    }

    equalsBtn.addEventListener('click', doEquals);
    clearBtn.addEventListener('click', doClear);
    exprInput.addEventListener('keydown', function (e) {
      if (e.key === 'Enter') doEquals();
    });

    var keys = document.querySelectorAll('[data-testid="calculator-key"]');
    keys.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var val = btn.getAttribute('data-value');
        exprInput.value += val;
      });
    });
  });
})();
