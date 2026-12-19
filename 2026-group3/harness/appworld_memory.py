"""Persistent, task-independent execution evidence for the accuracy profile."""
import ast
import re

from .coding_tools import schema


MEMORY_TOOLS = [
    schema('search_observations', 'Search exact previous cell outputs by relevant keywords; returns observation IDs and excerpts.',
           {'query': {'type': 'string'}}),
    schema('remember_progress', 'Save a concise plan, completed work, current evidence IDs, remaining actions and uncertainties. Replace the old notes with an updated summary.',
           {'notes': {'type': 'string'}}),
]

ACCURACY_SYSTEM = '''
Maintain progress across the stateful session. The execution ledger shows code facts (API calls and assigned variable names), actual outcomes, and observation IDs; names mentioned in failed code may not exist.
Use older observations and persistent Python variables before repeating discovery or modifying app state again.
Plan the required stages: identify the needed data, obtain the relevant records via documented APIs, complete the requested actions or calculations, verify the result, and submit with complete_task.
Save concise progress notes when a subgoal finishes or the task changes direction. Cite observation IDs; distinguish verified data, hypotheses, and unfinished work. Use search_observations when older evidence is needed, and read_observation for exact original output.
After a failed cell, use its error and the relevant API documentation to repair the particular call. Do not restart the task or repeat a failed call unchanged. If initial discovery is incomplete, inspect the missing API or data field rather than listing everything again.
For multi-page data, select the documented pagination arguments and verify completeness before computing totals or applying changes. Prefer collecting records in Python variables and printing concise computed results. User-facing task completion must be verified from actual observations.
Keep sufficient remaining calls for verification and complete_task. If a tool returns an execution error, some earlier statements in that cell may already have changed the simulated world; inspect before retrying. Never infer success just from absence of a printed error.
'''


def code_facts(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError):
        return [], []
    apis = set()
    assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            app = node.func.value
            if isinstance(app, ast.Attribute) and isinstance(app.value, ast.Name) and app.value.id == 'apis':
                apis.add(f'{app.attr}.{node.func.attr}')
    return sorted(apis), sorted(assigned)


class ExecutionMemory:
    def __init__(self, store, trace):
        self.store = store
        self.trace = trace
        self.ledger = []
        self.notes = ''

    def record(self, code, status, observation):
        apis, assigned = code_facts(code)
        self.ledger.append({'observation_id': observation['observation_id'], 'status': status,
                            'api_calls_in_code': apis, 'assigned_names_in_code': assigned,
                            'output_chars': observation['total_chars'], 'completed_api': observation['completed']})
        self.save()

    def save(self):
        self.trace.save_json('execution-memory.json', {'ledger': self.ledger, 'model_notes': self.notes})

    def remember(self, notes):
        if not isinstance(notes, str) or len(notes) > 2500:
            raise ValueError('notes must be text with at most 2500 characters')
        self.notes = notes
        self.save()
        return {'saved': True, 'note': 'Model working notes; verify against real observations.'}

    def search(self, query):
        if not isinstance(query, str) or not query.strip() or len(query)>500:
            raise ValueError('Provide relevant search keywords')
        terms = set(re.findall(r'\w+', query.casefold()))
        if not terms:
            raise ValueError('No searchable words')
        hits = []
        for index, output in self.store.outputs.items():
            # Search original strings; regex spans retain real character offsets,
            # including where case-folding could otherwise shift an index.
            matches = [m for m in re.finditer(r'\w+', output) if m.group().casefold() in terms]
            if not matches:
                continue
            coverage = len({m.group().casefold() for m in matches})
            offset = max(0, matches[0].start()-100)
            hits.append((coverage, index, offset))
        result=[]
        for _,index,offset in sorted(hits,reverse=True)[:5]:
            text=self.store.outputs[index][offset:offset+600]
            result.append({'observation_id':index,'offset':offset,'text':text})
        return {'hits':result,'note':'Exact excerpts; read_observation can retrieve original text. Empty search does not establish absence.'}

    def state(self, level=0):
        # Full ledger stays on disk. At tight context levels preserve latest
        # events and the explicit notes; original observations stay addressable.
        count=(48,24,12,6)[level]
        return {'execution_ledger':self.ledger[-count:], 'older_ledger_entries':max(0,len(self.ledger)-count),
                'model_progress_notes':self.notes, 'note':'API and name lists describe submitted code, not guarantees of successful assignments.'}
