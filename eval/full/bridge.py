import json, re
from actions import record


class Bridge:
    def __init__(self, world, trace):
        self.w = world
        self.trace = trace
        self.docs = {}
        self.active = set()
        self.now = self.execute(
            "import json\nfrom datetime import datetime\nprint(json.dumps(datetime.now().isoformat()))"
        )

    def execute(self, code):
        result = record(
            self.trace,
            "world.execute",
            {"code": code},
            lambda: str(self.w.execute(code)),
        )
        try:
            return json.loads(result)
        except ValueError:
            raise ValueError(result[-550:])

    def doc(self, key):
        if key not in self.docs:
            app, method = key.split(".")
            if not re.fullmatch("[a-z_]+[.][a-z_]+", key):
                raise ValueError("invalid API")
            self.docs[key] = self.execute(
                f"d=apis.api_docs.show_api_doc(app_name={app!r},api_name={method!r})\nprint(json.dumps(d['parameters']))"
            )
        return self.docs[key]

    def auth(self, app):
        if app in self.active:
            return
        ps = self.doc(app + ".login")
        field = "phone_number" if "phone" in ps[0]["description"] else "email"
        for key in ["supervisor.show_profile", "supervisor.show_account_passwords"]:
            self.doc(key)
        self.execute(f"""profile=apis.supervisor.show_profile()
accounts=apis.supervisor.show_account_passwords()
pw=next(x['password'] for x in accounts if x['account_name']=={app!r})
token_{app}=apis.{app}.login(username=profile[{field!r}],password=pw)['access_token']
print(json.dumps(bool(token_{app})))""")
        self.active.add(app)

    def api(self, key, **kw):
        params = {p["name"] for p in self.doc(key)}
        if not set(kw) <= params - {"access_token"}:
            raise ValueError("valid fields: " + str(sorted(params - {"access_token"})))
        auth = ""
        if "access_token" in params:
            app = key.split(".")[0]
            self.auth(app)
            auth = f"access_token=token_{app},"
        return self.execute(
            f"response=apis.{key}({auth}**{kw!r})\nprint(json.dumps(response,default=str))"
        )

    def pages(self, key, **kw):
        start = kw.pop("page_index", 0)
        size = kw.pop("page_limit", 20)
        if type(size) != int or type(start) != int or not 1 <= size <= 20 or start < 0:
            raise ValueError(
                "page_index must be nonnegative and page_limit must be 1..20"
            )
        out = []
        for page in range(start, start + 12):
            part = self.api(key, **kw, page_index=page, page_limit=size)
            if not isinstance(part, list):
                raise ValueError("expected list")
            out.extend(part)
            if len(part) < size:
                return out
        raise ValueError(
            "12 pages reached; use api for a single page or narrow the query"
        )
