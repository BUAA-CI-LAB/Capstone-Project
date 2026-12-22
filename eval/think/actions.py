"""Data-only interpreter. No model text is evaluated by the host Python runtime."""

import ast, operator, statistics, json, time

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Mult: operator.mul,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
METHODS = {
    str: "strip rstrip lstrip replace split rsplit splitlines startswith endswith lower upper title casefold join isdigit isalpha find count partition".split(),
    dict: ["get", "items", "keys", "values"],
    list: ["append", "extend", "index", "count", "sort", "reverse", "copy"],
}
PURE = {
    f.__name__: f
    for f in (
        len,
        sum,
        min,
        max,
        round,
        abs,
        float,
        int,
        str,
        sorted,
        list,
        dict,
        any,
        all,
        enumerate,
        zip,
        statistics.median,
        statistics.mean,
    )
}


def limited_range(*args):
    seq = range(*args)
    if len(seq) > 10000:
        raise ValueError("range exceeds 10000 items")
    return list(seq)


PURE["range"] = limited_range


def bounded(v):
    if type(v) in (
        enumerate,
        zip,
        type({}.items()),
        type({}.keys()),
        type({}.values()),
    ):
        v = list(v)
    if isinstance(v, int) and v.bit_length() > 512:
        raise ValueError("number too large")
    if len(json.dumps(v, allow_nan=False)) > 250000:
        raise ValueError("value too large")
    return v


def record(trace, tool, args, fn, changed=lambda: []):
    start = time.monotonic()
    rc = 1
    try:
        result = fn()
        rc = 0
        return result
    except Exception as e:
        result = str(e)
        raise
    finally:
        trace.record(
            "agent",
            type="tool",
            tool=tool,
            args=args,
            result=result,
            exit_code=rc,
            duration_ms=(time.monotonic() - start) * 1000,
            files_changed=changed(),
        )


class Actions:
    def __init__(self, trace, tools, values=None):
        self.trace = trace
        self.tools = tools
        self.values = values or {}
        self.finished = False
        self.output = []
        self.count = 0
        self.last = None
        self.calls = []
        self.attempts = 0
        self.review = False

    def run(self, code):
        self.output = []
        self.confirming = self.review
        self.review = False
        self.last = None
        self.calls = []
        tree = ast.parse(code)
        if self.confirming:
            statement = tree.body[0] if len(tree.body) == 1 else None
            call = statement.value if isinstance(statement, ast.Expr) else None
            self.confirming = (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "finish"
                and sum(isinstance(node, ast.Call) for node in ast.walk(call)) == 1
            )
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                raise ValueError(
                    "Imports are disabled. Rewrite using only the listed builtins and registered tools."
                )
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name):
                    if n.func.id not in {*self.tools, *PURE, "print"}:
                        raise ValueError("unknown function " + n.func.id)
                elif not isinstance(n.func, ast.Attribute) or not any(
                    n.func.attr in m for m in METHODS.values()
                ):
                    raise ValueError(
                        "unsupported method " + getattr(n.func, "attr", "")
                    )
            if isinstance(
                n,
                (
                    ast.While,
                    ast.Lambda,
                    ast.FunctionDef,
                    ast.ClassDef,
                ),
            ):
                raise ValueError(
                    "Only data expressions, assignments, if and for are available."
                )
        self.block(tree.body)
        return (
            "\n".join(self.output)[:16000]
            or "No visible output. Use print() to inspect data."
        )

    def bind(self, n, v):
        if isinstance(n, ast.Name):
            self.values[n.id] = bounded(v)
        elif isinstance(n, (ast.Tuple, ast.List)):
            for k, item in zip(n.elts, v, strict=True):
                self.bind(k, item)
        else:
            raise ValueError("assign to a variable")

    def block(self, body):
        for n in body:
            if self.finished or self.review:
                return
            if isinstance(n, ast.Expr):
                self.val(n.value)
            elif isinstance(n, ast.Assign):
                self.bind(n.targets[0], self.val(n.value))
            elif isinstance(n, ast.AugAssign):
                self.bind(
                    n.target, self.calc(n.op, self.val(n.target), self.val(n.value))
                )
            elif isinstance(n, ast.If):
                self.block(n.body if self.val(n.test) else n.orelse)
            elif isinstance(n, ast.For):
                for v in list(self.val(n.iter)):
                    if self.finished or self.review:
                        return
                    self.bind(n.target, v)
                    self.block(n.body)
            else:
                raise ValueError(type(n).__name__ + " is unsupported")

    def calc(self, op, a, b):
        if isinstance(op, (ast.Mult, ast.Mod, ast.FloorDiv)) and (
            type(a) not in (float, int) or type(b) not in (float, int)
        ):
            raise ValueError("operation requires numbers")
        if type(op) not in OPS:
            raise ValueError("unsupported operator " + type(op).__name__)
        return bounded(OPS[type(op)](a, b))

    def val(self, n):
        self.count += 1
        if self.count > 40000 or self.finished or self.review:
            raise ValueError("execution limit")
        v = self.val
        if n is None:
            return None
        if isinstance(n, ast.Name):
            return self.values[n.id]
        if isinstance(n, ast.Constant):
            return bounded(n.value)
        if isinstance(n, (ast.List, ast.Tuple)):
            return bounded([v(x) for x in n.elts])
        if isinstance(n, ast.Dict):
            return bounded({v(k): v(x) for k, x in zip(n.keys, n.values)})
        if isinstance(n, ast.Subscript):
            return v(n.value)[v(n.slice)]
        if isinstance(n, ast.Slice):
            return slice(v(n.lower), v(n.upper), v(n.step))
        if isinstance(n, ast.BinOp):
            return self.calc(n.op, v(n.left), v(n.right))
        if isinstance(n, ast.UnaryOp):
            return {ast.Not: operator.not_, ast.USub: operator.neg}[type(n.op)](
                v(n.operand)
            )
        if isinstance(n, ast.Compare):
            left = v(n.left)
            for op, node in zip(n.ops, n.comparators):
                right = v(node)
                if not self.calc(op, left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return v(n.body if v(n.test) else n.orelse)
        if isinstance(n, ast.BoolOp):
            for x in n.values:
                result = v(x)
                if bool(result) == isinstance(n.op, ast.Or):
                    break
            return result
        if isinstance(n, ast.JoinedStr):
            return bounded("".join(str(v(x)) for x in n.values))
        if isinstance(n, ast.FormattedValue):
            value = v(n.value)
            if n.format_spec:
                import re

                spec = v(n.format_spec)
                if not re.fullmatch(r"[0-9]{0,2}(?:[.][0-9]{1,2})?[df%]?", spec):
                    raise ValueError("unsupported numeric format")
                return format(value, spec)
            return str(value)
        if isinstance(n, (ast.ListComp, ast.GeneratorExp)) and len(n.generators) == 1:
            g = n.generators[0]
            items = []
            size = 0
            for item in list(v(g.iter)):
                self.bind(g.target, item)
                if all(v(x) for x in g.ifs):
                    y = v(n.elt)
                    size += len(json.dumps(y))
                    if size > 200000:
                        raise ValueError("collection too large")
                    items.append(y)
            return items
        if not isinstance(n, ast.Call):
            raise ValueError("Unsupported expression " + type(n).__name__)
        args = [v(a) for a in n.args]
        kw = {a.arg: v(a.value) for a in n.keywords}
        if isinstance(n.func, ast.Attribute):
            obj = v(n.func.value)
            method = n.func.attr
            if method not in METHODS.get(type(obj), []):
                raise ValueError("unsupported method " + method)
            if method in ("append", "extend"):
                extra = [args[0]] if method == "append" else list(args[0])

                def contains_target(x):
                    return x is obj or (
                        isinstance(x, (list, tuple, dict))
                        and any(
                            contains_target(y)
                            for y in (x.values() if isinstance(x, dict) else x)
                        )
                    )

                if contains_target(extra):
                    raise ValueError("circular list")
                bounded(obj + extra)
            if (
                method in ("join", "replace")
                and sum(len(str(x)) for x in [obj, *args]) > 450
            ):
                raise ValueError("large string operation")
            return bounded(getattr(obj, method)(*args, **kw))
        name = n.func.id
        if name == "print":
            if len(self.output) < 50:
                self.output.append(" ".join(map(str, args))[:15000])
            return
        if name in PURE:
            return bounded(PURE[name](*args, **kw))
        if self.finished:
            raise ValueError("already finished")
        if name == "finish" and not self.confirming:
            self.review = True
            self.output.append(
                "Finish proposed, not submitted. Check the user goal against the observed results. If complete call finish again with the final arguments. Otherwise choose your own next action."
            )
            return
        self.attempts += 1
        if self.attempts > 100:
            raise ValueError("tool budget exhausted")
        tool = self.tools[name]
        out = bounded(tool(*args, **kw))
        self.calls.append(
            str(kw.get("key", args[0] if args else name))[:72]
            if name in ("api", "pages")
            else name
        )
        self.last = out
        if name == "finish":
            self.finished = True
        if len(self.output) < 50:
            text = str(out)
            self.output.append(
                name
                + " => "
                + (
                    text
                    if len(text) <= 15000
                    else text[:13000]
                    + " … [truncated, full result stored] … "
                    + text[-1800:]
                )
            )
        return out
