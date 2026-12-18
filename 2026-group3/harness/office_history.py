"""Task-local dialogue indexing, without reference labels or task-specific hints."""
import json
import math
import re
from collections import Counter


def words(text):
    return re.findall(r'[\w]+', text.lower(), re.UNICODE)


class History:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding='utf-8'))
        self.turns = []
        def visit(value, session='', date=''):
            if isinstance(value, list):
                for item in value:
                    visit(item, session, date)
            elif isinstance(value, dict):
                if isinstance(value.get('text'), str):
                    self.turns.append({'index': len(self.turns), 'session': session, 'date': date,
                                       'speaker': value.get('speaker', ''), 'ts': value.get('ts', ''), 'text': value['text']})
                elif 'conversation' in value:
                    visit(value['conversation'])
                else:
                    for key, child in value.items():
                        if re.fullmatch(r'session_\d+', key):
                            visit(child, key, str(value.get(key + '_date_time', '')))
        visit(data)
        self.tokens = [words(turn['text']) for turn in self.turns]
        self.document_frequency = Counter(token for row in self.tokens for token in set(row))

    def overview(self):
        sessions = {}
        for turn in self.turns:
            sessions[turn['session']] = turn['date']
        return {'turns': len(self.turns), 'sessions': sessions}

    def search(self, query):
        query = words(query)
        if not query:
            raise ValueError('query must contain search words')
        scores = []
        total = len(self.turns)
        for index, tokens in enumerate(self.tokens):
            score = 0
            for token in set(query):
                count = tokens.count(token)
                if count:
                    df = self.document_frequency[token]
                    score += (1 + math.log(count)) * (1 + math.log((total + 1) / (df + 1))) / (1 + len(tokens) / 100)
            if score:
                scores.append((score, index))
        hits = []
        for score, index in sorted(scores, reverse=True)[:6]:
            turn = self.turns[index]
            hits.append({**turn, 'text': turn['text'][:700], 'total_chars': len(turn['text']), 'score': score})
        return {'hits': hits, 'note': 'Search snippets; history_read supplies exact text and continuation. Empty hits do not prove absence; try names/synonyms.'}

    def read(self, index, offset):
        if type(index) is not int or not 0 <= index < len(self.turns) or type(offset) is not int or offset < 0:
            raise ValueError('invalid history index/offset')
        turn = self.turns[index]
        text = turn['text']
        excerpt = text[offset:offset + 6000]
        return {**turn, 'text': excerpt, 'offset': offset, 'total_chars': len(text),
                'next_offset': offset + len(excerpt) if offset + len(excerpt) < len(text) else None,
                'next_index': index + 1 if index + 1 < len(self.turns) else None}
