"""Late-stage control for AppWorld. No hidden state, answers or task-specific actions."""
from .appworld_guard import REVIEW, completion_kind
from .coding_tools import schema


FINAL_TOOL = schema('review_and_submit',
    'Only for a verified result. Cite successful observations including the latest cell, '
    'review all requirements, then submit a single standalone completion cell. No other operations.',
    {**REVIEW['function']['parameters']['properties'],
     'code': {'type': 'string', 'description': 'A single apis.supervisor.complete_task(...) statement. '
              'Use existing Python variables for the answer. No preparation or other app calls.'}})

LATE_GUIDANCE = """
Budget management: use persistent Python variables and compute with short code. Do not copy long
lists into new cells. Filter, aggregate and format the answer in Python. Print only counts and key
evidence. Group independent reads in one bounded cell if useful. Do not batch unverified writes.
Inspect actual effects before retrying. Do not rescan all APIs when one specific fact is missing.
In this phase review_and_submit is an alternative to review_submission followed by execute_python:
it performs BOTH steps and requires the same evidence, a checklist and standalone completion code.
Never submit an unverified result to beat a deadline. Never infer success from a tool's ok status alone.
"""


class BudgetPlan:
    """Retain guarded behavior until resource pressure or a cut-off response."""
    def __init__(self, trace):
        self.trace = trace
        self.active = False
        self.recovering = False
        self.cuts = 0

    def update(self, calls_left, tools_left, seconds_left, step):
        if not self.active and (min(calls_left, tools_left) <= 12 or seconds_left <= 300 or self.recovering):
            self.active = True
            trigger = 'length' if self.recovering else ('time' if seconds_left <= 300 else 'calls')
            self.trace.event('budget_phase', step=step, status=trigger,
                             calls_left=calls_left, tools_left=tools_left)

    def cut(self):
        self.cuts += 1
        self.recovering = True
        return ('The last generation hit its output limit. NO part of that reply was executed. '
                'Discard the partial code. Resume from existing variables and the last actual observation. '
                'Send one short complete tool call. Split preparation and checking into small cells. '
                'Use loops or comprehensions over saved data instead of copying values.')

    def progress(self, name, status, step):
        if self.recovering and status == 'ok' and name in ('execute_python', 'review_and_submit'):
            self.trace.event('resume_after_length', step=step, status='cell_ok')
            self.recovering = False
            self.cuts = 0

    def instruction(self, guard, calls_left, tools_left, seconds_left):
        left = min(calls_left, tools_left)
        ledger = guard.memory.ledger
        latest = ledger[-1] if ledger else None
        info = {'turns_available_at_most': left, 'seconds_left': int(seconds_left),
                'last_cell_id': latest['observation_id'] if latest else None,
                'last_cell_status': latest['status'] if latest else None}
        if self.recovering:
            info['recovery'] = ('Truncated reply discarded. Use a fresh compact cell, aim for under '
                                + ('100' if self.cuts > 1 else '250') + ' tokens. Never paste large data.')
        if guard.review is not None:
            info['next'] = 'Review is current. If complete, use execute_python for only the standalone completion call now.'
        elif left <= 1:
            info['next'] = ('Last opportunity. If all requirements have evidence, use review_and_submit now. '
                            'Do not invent missing evidence or claim unperformed actions.')
        elif left <= 4 or seconds_left <= 120:
            info['next'] = ('Check only the remaining gap. Verify the result and prepare the final answer in a variable. '
                            'Reserve one turn for review_and_submit. If already verified, submit now.')
        else:
            info['next'] = ('Identify the outstanding requirement. Reuse saved data, finish necessary work and '
                            'reserve time for verification and submission. Do not restart discovery.')
        if latest and latest['status'] != 'ok':
            info['error_repair'] = ('Last cell was unsuccessful. Inspect partial effects and fix that specific error. '
                                    'A new successful verification is needed before submission.')
        return info

    def validate_final(self, args, guard):
        if not self.active or not isinstance(args, dict) or set(args) != {'code','checklist','evidence_ids'}:
            raise ValueError('review_and_submit requires code, checklist and evidence_ids in the final phase.')
        if not isinstance(args['code'], str) or completion_kind(args['code']) != 'standalone':
            raise ValueError('No code ran. Supply only the standalone completion statement with an already prepared value.')
        guard.review_submission(args['evidence_ids'], args['checklist'])
        return {'code': args['code']}
