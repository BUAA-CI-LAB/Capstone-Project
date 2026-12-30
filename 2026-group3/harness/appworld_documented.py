"""Public API catalog and task-independent error recovery guidance."""
import ast
import re

from .coding_tools import schema

CATALOG = schema('list_available_apis', 'List actual public API names for an app, or pass an empty app for app names. Read the exact API document before an unfamiliar call.',
                 {'app': {'type': 'string'}})

GUIDANCE = """
Use the public API catalog and exact API docs before guessing endpoint names or parameters.
Login returns credentials for subsequent calls; do not assume login changes API authentication state.
Keep each app's credentials and access token in separate persistent Python variables. Read the login
schema to determine whether username is an email, phone or other identifier. Never print or copy
credential values; print response keys only and extract the documented token into a variable.
For 401, inspect the failing endpoint's required authentication argument and reuse the saved token;
for 422, inspect the exact required parameters and types. If an endpoint is unavailable, list the
real API names rather than inventing another name. APIs are already provided in the Python session.
Use existing observations and variables. After a write verify its effect before any further write.
Use bounded queries and compact summaries. Preserve enough calls to verify every requirement.
"""


class PublicDocs:
    def __init__(self, catalog):
        self.catalog = {app: sorted(set(names)) for app, names in catalog.items()}
        self.refs = {}
        self.last_error = None

    def list(self, app):
        if not app:
            return {'apps': sorted(self.catalog)}
        if app not in self.catalog:
            raise ValueError('Unknown app. List available apps first.')
        return {'app': app, 'apis': self.catalog[app]}

    def record(self, code, status, output, observation_id):
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return
        if status == 'ok':
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if ast.unparse(node.func) != 'apis.api_docs.show_api_doc':
                    continue
                args = {kw.arg: kw.value.value for kw in node.keywords
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)}
                app, api = args.get('app_name'), args.get('api_name')
                if app in self.catalog and api in self.catalog[app]:
                    self.refs[app+'.'+api] = observation_id
            self.last_error = None
        else:
            match = re.search(r'Response status code is (401|422)', output)
            hint = ('Read exact API documentation and use saved per-app authentication variables.'
                    if match and match.group(1)=='401' else
                    'Read exact API documentation and match required parameters.'
                    if match else
                    'Inspect the actual error and list available APIs if the endpoint is unknown.')
            self.last_error = {'observation_id': observation_id, 'hint': hint}

    def state(self, level):
        return {'public_apps': sorted(self.catalog),
                'api_document_observations': dict(list(self.refs.items())[-(24,12,6,3)[level]:]),
                'last_api_error': self.last_error}
