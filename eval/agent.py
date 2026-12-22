"""Discover the simulator's API metadata. Only model calls initiate business actions."""

import re
from datetime import datetime
from actions import record
from bridge import Bridge
from loop import drive

REFERENCE = """Use the full app.method string as tool, and the documented keyword parameters as args. Alternatively api(key, **kwargs) calls one documented app endpoint. key is a string 'app.method'. Put key and all endpoint parameters directly in args. Authentication is automatic. Results are Python lists or dictionaries. The search list is partial. api can access any method returned by catalog.
pages(key, page_index=0, page_limit=20, **kwargs) collects paginated list results automatically (only if page_index and page_limit exist).
catalog(app) lists method names for an app. docs(key) gives parameter details.
finish(answer=None) submits and stops. Provide the answer only for a question. Simulated local date/time and weekday: """


def words(x):
    return {w.rstrip("s") for w in re.findall("[a-z]{3,}", x.lower())}


class Agent:
    def __init__(self, w, t, client):
        self.t = t
        self.client = client
        self.goal = w.task.instruction
        self.b = Bridge(w, t)
        self.methods = {}
        apps = self.b.execute(
            "print(json.dumps(apis.api_docs.show_app_descriptions()))"
        )
        self.apps = {
            a["name"]: a["description"]
            for a in apps
            if a["name"] not in ("api_docs", "supervisor")
            and re.fullmatch("[a-z_]+", a["name"])
        }
        for app in self.apps:
            meta = self.b.execute(
                f"print(json.dumps(apis.api_docs.show_api_descriptions(app_name={app!r})))"
            )
            for m in meta:
                if m["name"] not in ("login", "logout") and re.fullmatch(
                    "[a-z_]+", m["name"]
                ):
                    self.methods[app + "." + m["name"]] = m["description"]

    def catalog(self, app):
        if app not in self.apps:
            raise ValueError("unknown app")
        return sorted(k for k in self.methods if k.startswith(app + "."))

    def docs(self, key):
        if key not in self.methods:
            raise ValueError("unknown endpoint; use catalog(app)")
        return [p for p in self.b.doc(key) if p["name"] != "access_token"]

    def api(self, key, **kw):
        self.docs(key)
        return self.b.api(key, **kw)

    def pages(self, key, **kw):
        if not {"page_index", "page_limit"} <= {p["name"] for p in self.docs(key)}:
            raise ValueError("not paginated")
        return self.b.pages(key, **kw)

    def finish(self, answer=None):
        return self.b.api(
            "supervisor.complete_task",
            **({} if answer is None else {"answer": str(answer)}),
        )

    def index(self):
        query = words(self.goal)

        def score(k):
            app, method = k.split(".")
            return (
                4 * len(words(method) & query)
                + len(words(self.methods[k]) & query)
                + 3 * len(words(app) & query)
                + len(words(self.apps[app]) & query)
            )

        lines = []
        self.client.endpoints = sorted(
            sorted(self.methods, key=score, reverse=True)[:10]
        )
        for k in self.client.endpoints:
            fields = [
                p["name"] + ("" if p.get("required") else "?") for p in self.docs(k)
            ]
            lines.append(k + "(" + ", ".join(fields) + ") " + self.methods[k][:100])
        return "\n".join(sorted(lines))

    def wrap(self, name):
        def call(*args, **kw):
            return record(
                self.t,
                name,
                dict(positional=args, keyword=kw),
                lambda: getattr(self, name)(*args, **kw),
            )

        return call

    async def solve(self):
        tools = {k: self.wrap(k) for k in ["catalog", "docs", "api", "pages", "finish"]}
        info = (
            REFERENCE
            + self.b.now
            + " "
            + datetime.fromisoformat(self.b.now).strftime("%A")
            + "\nApps: "
            + str(self.apps)
            + "\nSearch matches (optional fields marked ?, unordered):\n"
            + self.index()
        )
        return await drive(
            self.t, self.client, tools, {"goal": self.goal}, info, self.goal
        )
