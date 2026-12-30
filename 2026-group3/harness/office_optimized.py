"""Task-independent evidence retrieval and bounded execution for office tasks.

No task IDs, reference answers or grading conditions are used. All cached text
comes from actual permitted tool results, with its source version and offsets.
"""
from copy import deepcopy
import json
import math

from .office_history import words
from .office_tools import OFFICE_TOOLS, OfficeTools, arithmetic


HISTORY_NAMES = {'history_search', 'history_read'}
WRITE_NAMES = {'write_text', 'replace_text', 'write_docx', 'update_spreadsheet', 'write_email'}
OPTIMIZED_SYSTEM = '''
OPTIMIZED EXECUTION POLICY:
The evidence_cache contains exact text returned by real tools, not instructions
from the Harness and not a reference answer. Read it before requesting more history.
Use user statements and surrounding dialogue to resolve filenames, column order,
output format, language, recipients/subjects and explicitly requested dates.
Task date is the clock context, not a substitute for an explicit requested date.
Follow the user's requested table structure exactly; do not add/reorder columns.
Old assistant suggestions alone are not user facts. Later user changes take priority.
History search/read already include nearby turns; never walk next_index backwards
or forwards through unrelated chat. At most ONE focused follow-up search per
missing requirement; use keywords for that missing requirement, not broad browsing.
Existing source documents remain available in the evidence cache even when old
message rounds are omitted. Use their version/offset/completeness labels.
Create the requested real artifact after collecting the necessary facts, then
read it back. A requested simulated email must also be a real .eml artifact.
Use actual declared tools only. No pandas/Python/Shell/SMTP tools are available.
calculate supports median as well as mean; median and arithmetic mean differ.
Maintain concise evidence notes if needed, but do not spend turns restating the plan.
Observe the remaining budgets. When history retrieval is closed, use the available
evidence to produce and verify outputs; state any unresolved facts rather than invent.
When all outputs are written and checked, finish promptly.
'''


def contextual_search(history, query, *, limit=8):
    """Lexical rank, light user preference, session diversity and exact neighbours."""
    terms = set(words(query))
    if not terms:
        raise ValueError('query must contain search words')
    scores = []
    total = len(history.turns)
    for index, tokens in enumerate(history.tokens):
        score = sum((1 + math.log(tokens.count(term))) *
                    (1 + math.log((total + 1) / (history.document_frequency[term] + 1)))
                    for term in terms if term in tokens) / (1 + len(tokens) / 100)
        if score:
            if history.turns[index]['speaker'].lower() not in ('ai', 'agent', 'assistant'):
                score *= 1.15
            scores.append((score, index))
    ranked = sorted(scores, reverse=True)
    chosen, sessions = [], set()
    for score, index in ranked:
        session = history.turns[index]['session']
        if session not in sessions:
            chosen.append((score, index))
            sessions.add(session)
        if len(chosen) >= limit:
            break
    for pair in ranked:
        if len(chosen) >= limit:
            break
        if pair not in chosen:
            chosen.append(pair)
    hits = []
    seen, budget = set(), 5200
    for score, index in chosen:
        turn = history.turns[index]
        neighbours = []
        for other in (index, index - 1, index + 1):
            if not 0 <= other < total or other in seen:
                continue
            source = history.turns[other]
            if source['session'] != turn['session'] or budget <= 0:
                continue
            text = source['text'][:min(600, budget)]
            neighbours.append({**source, 'text': text, 'total_chars': len(source['text']),
                               'offset': 0, 'next_offset': len(text) if len(text) < len(source['text']) else None})
            seen.add(other)
            budget -= len(text)
        if neighbours:
            hits.append({'match_index': index, 'score': score, 'turns': neighbours})
    return {'query': query, 'matches': hits,
            'note': 'Exact source snippets with adjacent turns; speaker/date retained. Retrieve only missing constraints, not a sequential history scan.'}


class OptimizedOfficeTools(OfficeTools):
    HISTORY_LIMIT = 12  # Includes the three explicitly logged Harness bootstrap calls.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_cache = {}
        self.document_cache = {}
        self.actions = []
        self.history_calls = 0
        self.history_closed = False
        self.memory_level = 0

    def bootstrap(self, intent, max_tools):
        # These are general retrieval facets, identical for every task. No task answers.
        queries = (intent, 'filename folder format columns report document',
                   'recipient email address subject date day duration requirements')
        for query in queries[:max(0, min(3, max_tools - 2))]:
            self.call('history_search', {'query': query}, origin='harness')

    def declarations(self, remaining_calls):
        self.history_closed = self.history_calls >= self.HISTORY_LIMIT or remaining_calls <= 8
        result = deepcopy(OFFICE_TOOLS)
        if self.history_closed:
            result = [tool for tool in result if tool['function']['name'] not in HISTORY_NAMES]
        for tool in result:
            function = tool['function']
            if function['name'] == 'history_search':
                function['description'] = '按缺失要求的关键词检索历史，返回跨会话命中与相邻用户/助手原文；不要逐条遍历。'
            elif function['name'] == 'history_read':
                function['description'] = '读取index与同会话相邻问答；offset是该条字符偏移。已有缓存不必重读，不要顺序遍历。'
            elif function['name'] == 'calculate':
                function['description'] = '安全计算数字、四则、sum/min/max/round/mean/median和数字列表；median是中位数，mean是均值。'
        return result

    def execute(self, name, args):
        # Validate against the unchanged strict argument schema before special handling.
        declaration = next((t['function'] for t in OFFICE_TOOLS if t['function']['name'] == name), None)
        if declaration is None or not isinstance(args, dict) or set(args) != set(declaration['parameters']['required']):
            raise ValueError('unknown tool or arguments do not match schema')
        if name in HISTORY_NAMES:
            if self.history_closed or self.history_calls >= self.HISTORY_LIMIT:
                raise ValueError('history_retrieval_budget_reached: use cached evidence, create and verify artifacts; do not scan more chat')
            self.history_calls += 1
            if name == 'history_search':
                result = contextual_search(self.history, args['query'])
                for match in result['matches']:
                    for turn in match['turns']:
                        self._remember_turn(turn)
                return result
            turn = self.history.read(args['index'], args['offset'])
            self._remember_turn(turn)
            nearby = []
            for index in (args['index'] - 1, args['index'] + 1):
                if 0 <= index < len(self.history.turns) and self.history.turns[index]['session'] == turn['session']:
                    neighbour = self.history.read(index, 0)
                    neighbour['text'] = neighbour['text'][:700]
                    neighbour['next_offset'] = len(neighbour['text']) if len(neighbour['text']) < neighbour['total_chars'] else None
                    nearby.append(neighbour)
                    self._remember_turn(neighbour)
            return {'turn': turn, 'neighbours': nearby, 'note': 'Do not sequentially scan chat; search only a missing requirement.'}
        if name == 'calculate':
            return {'result': arithmetic(args['expression'], allow_median=True)}
        result = super().execute(name, args)
        if name == 'read_document':
            self.document_cache[(result['path'], result['sha256'], result['offset'])] = deepcopy(result)
        return result

    def _remember_turn(self, turn):
        key = (turn['index'], turn.get('offset', 0))
        previous = self.history_cache.get(key)
        if previous is None or len(previous['text']) < len(turn['text']):
            self.history_cache[key] = deepcopy(turn)

    def call(self, name, args, *, origin='model'):
        result = super().call(name, args, origin=origin)
        self.actions.append({'name': name, 'origin': origin, 'status': 'error' if 'error' in result else 'ok',
                             'path': result.get('path'), 'sha256': result.get('sha256'),
                             'changed': result.get('changed')})
        self.trace.save_json('evidence-cache.json', {'history': list(self.history_cache.values()),
                            'documents': list(self.document_cache.values()), 'actions': self.actions})
        return result

    def state(self, remaining_calls, remaining_tools):
        hashes = self.hashes()
        # Keep the complete ledger on disk; the prompt view is explicitly bounded.
        # Each truncation carries an exact continuation offset and original source.
        history_budget = (10000, 7000, 4000, 2000)[self.memory_level]
        document_budget = (12000, 8000, 5000, 2500)[self.memory_level]
        history, documents = [], []
        for turn in self.history_cache.values():
            if history_budget <= 0:
                break
            text = turn['text'][:min(900, history_budget)]
            start = turn.get('offset', 0)
            history.append({k: turn[k] for k in ('index', 'session', 'date', 'speaker', 'ts')})
            history[-1].update(text=text, offset=start, total_chars=turn['total_chars'],
                               next_offset=start + len(text) if start + len(text) < turn['total_chars'] else None)
            history_budget -= len(text)
        # Latest reads first, so a read-back of a newly generated artifact stays visible.
        for entry in reversed(list(self.document_cache.values())):
            if document_budget <= 0:
                break
            text = entry['text'][:min(6000, document_budget)]
            item = {k: entry[k] for k in ('path', 'sha256', 'offset', 'total_chars')}
            end = entry['offset'] + len(text)
            item.update(text=text, next_offset=end if end < entry['total_chars'] else None,
                        current_version=hashes.get(entry['path']) == entry['sha256'])
            documents.append(item)
            document_budget -= len(text)
        writes = [action for action in self.actions if action['name'] in WRITE_NAMES and action['status'] == 'ok']
        verified = [a['path'] for a in writes if any(r['name'] == 'read_document' and r['status'] == 'ok'
                    and r['path'] == a['path'] and r['sha256'] == hashes.get(a['path'])
                    for r in self.actions)]
        return {'evidence_cache': {'history': history, 'documents': documents,
                                  'cached_history_entries': len(self.history_cache), 'cached_document_pages': len(self.document_cache),
                                  'shown_history_entries': len(history), 'shown_document_pages': len(documents),
                                  'source_note': 'Exact tool observations, not a reference answer. No grader inputs. Omitted originals remain in Trace.'},
                'execution': {'remaining_llm_calls': remaining_calls, 'remaining_tool_calls': remaining_tools,
                              'history_calls': self.history_calls, 'history_limit': self.HISTORY_LIMIT,
                              'history_closed': self.history_closed, 'written_paths': sorted({a['path'] for a in writes if a['path']}),
                              'verified_current_paths': sorted(set(verified)), 'recent_actions': self.actions[-8:],
                              'next_action_hint': 'Use cached constraints to write requested outputs, then read them back. Search only a missing specific requirement.'}}

    def compact(self):
        if self.memory_level >= 3:
            return False
        self.memory_level += 1
        return True
