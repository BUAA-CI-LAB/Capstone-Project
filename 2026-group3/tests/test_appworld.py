"""Offline contract tests; actual AppWorld installation/data and model need DGX smoke."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.appworld_worker import validate_code
from harness.appworld_agent import ObservationStore, run_task
from harness.appworld_memory import ExecutionMemory, code_facts
from harness.trace import Trace
from evaluation import prepare_appworld
from evaluation.export_appworld import export


class AppWorldTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_valid_generated_python_and_public_api_calls(self):
        validate_code('from datetime import datetime\nitems = apis.demo.list_items()\nprint(sum(x["price"] for x in items))', {('demo','list_items')})
        validate_code('print(apis.api_docs.show_app_descriptions())', {('api_docs','show_app_descriptions')})

    def test_blocks_host_access_internal_apis_and_unapproved_calls(self):
        for code in ('import os\nprint(os.listdir())', 'print(open("private.txt").read())', 'print(apis.__dict__)',
                     'x = apis.demo', 'print(apis.demo.hidden())', 'print(globals())', 'from appworld import AppWorld'):
            with self.subTest(code=code), self.assertRaises(ValueError): validate_code(code, {('demo','list_items')})

    def test_observation_paging_preserves_all_data_for_both_profiles(self):
        data = '0123456789'*1550
        for profile, limit in [('baseline',10000),('optimized',3500)]:
            trace=Trace(self.root/profile); store=ObservationStore(trace,profile)
            page=store.add(data); parts=[page['text']]
            self.assertEqual(len(page['text']),limit)
            while page['next_offset'] is not None:
                page=store.read(1,page['next_offset']); parts.append(page['text'])
            self.assertEqual(''.join(parts),data)
            self.assertEqual(json.loads((trace.root/'observation-001.json').read_text())['output'],data)

    def run_mock(self, responses, outputs, profile='optimized', max_calls=8):
        trace=Trace(self.root/'traces'); sent=[]; prompts=[]
        class Worker:
            def __init__(self,*args): pass
            def receive(self,timeout): return {'status':'ready','task':{'instruction':'Synthetic test','supervisor':{}}}
            def execute(self,code,timeout): sent.append(code); return outputs.pop(0)
            def close(self): pass
        class Client:
            def __init__(self,*args): self.calls=self.tokenize_calls=0; self.timings=[]
            def chat(self,prompt,**kwargs): prompts.append(prompt); self.calls+=1; return responses.pop(0)
            def total_tokens(self): return self.calls*10
            def snapshot_metrics(self,phase): pass
        args=SimpleNamespace(root=self.root,label='fixture',profile=profile,model='fixture',base_url='http://fixture/v1',
                             max_calls=max_calls,max_tools=max_calls+5,max_seconds=30,request_timeout=10,max_output_tokens=256)
        with patch('harness.appworld_agent.MetricsSampler') as sampler,redirect_stdout(io.StringIO()):
            sampler.return_value.stop.return_value={'stopped':True}
            row=run_task(args,'fixture',trace,'commit',worker_factory=Worker,client_factory=Client)
        self.prompts=prompts
        return row,sent,trace

    @staticmethod
    def response(name='execute_python',args=None,reason='tool_calls'):
        return {'choices':[{'finish_reason':reason,'message':{'role':'assistant','content':None,'tool_calls':[
            {'id':'call','type':'function','function':{'name':name,'arguments':json.dumps(args or {'code':'print(1)'})}}]}}]}

    def test_execution_only_stops_on_confirmed_completion_and_retains_real_counts(self):
        rows=[self.response(),self.response(args={'code':'print(2)'})]
        result,sent,trace=self.run_mock(rows,[{'status':'ok','output':'1','completed':False},{'status':'ok','output':'2','completed':True}])
        self.assertEqual(sent,['print(1)','print(2)']); self.assertEqual(result['status'],'model_completed')
        self.assertEqual(result['tool_calls'],2); self.assertIsNone(result['official_score'])
        self.assertEqual(result['execute_calls'],2)

    def test_truncated_calls_never_execute(self):
        result,sent,trace=self.run_mock([self.response(reason='length'),self.response()],
                                       [{'status':'ok','output':'done','completed':True}])
        self.assertEqual(sent,['print(1)']); self.assertEqual(result['truncated_requests'],1)
        self.assertEqual(result['llm_calls'],2)

    def test_model_claim_without_completion_is_incomplete(self):
        response={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'Done'}}]}
        result,sent,_=self.run_mock([response]*3,[])
        self.assertEqual(result['status'],'incomplete'); self.assertEqual(sent,[])
        self.assertFalse(result['completed_api'])

    def test_prepare_uses_only_fixed_ids_in_official_dataset_reader(self):
        import sys,types
        ids=prepare_appworld.CONFIG['task_ids']; root=self.root
        (root/'data/datasets').mkdir(parents=True)
        for task in ids: (root/'data/tasks'/task).mkdir(parents=True)
        module=types.ModuleType('appworld'); module.update_root=lambda path: None
        def load(name):
            if name=='dev': return ['dev_fixture_1']
            if name=='test_normal': return ids
            if name==prepare_appworld.CONFIG['dataset']: return (root/'data/datasets'/f'{name}.txt').read_text().splitlines()
            return []
        module.load_task_ids=load
        with patch.dict(sys.modules,{'appworld':module}), patch.object(prepare_appworld,'version',return_value=prepare_appworld.CONFIG['appworld_version']):
            result=prepare_appworld.check(root)
        self.assertEqual(result['task_ids'],ids); self.assertEqual(result['dev_smoke_task_id'],'dev_fixture_1')

    def test_export_omits_raw_code_observations_and_grading_conditions(self):
        label='fixture'; run=self.root/'runs'/label; trace=run/'agent/traces/test/run'; trace.mkdir(parents=True)
        (run/'summary.json').write_text('{}'); (trace/'manifest.json').write_text('{}')
        (run/'tasks.jsonl').write_text(json.dumps({'task_id':'fixture','trace':'agent/traces/test/run','stop_reason':'PRIVATE_RAW'})+'\n')
        (trace/'events.jsonl').write_text(json.dumps({'kind':'tool','name':'execute_python','result':'PRIVATE_RAW','arguments_json':'PRIVATE_RAW'})+'\n')
        (trace/'observation-001.json').write_text('PRIVATE_RAW')
        grade=self.root/'experiments/outputs'/label/'evaluations'; grade.mkdir(parents=True)
        fixture={'aggregate':{'task_goal_completion':100},'individual':{task:{'success':True,'failures':['PRIVATE_RAW']} for task in prepare_appworld.CONFIG['task_ids']}}
        (grade/(prepare_appworld.CONFIG['dataset']+'.json')).write_text(json.dumps(fixture))
        with redirect_stdout(io.StringIO()): result=export(self.root,label,self.root/'export',repo=self.root)
        self.assertEqual(result['passed'],5)
        for file in (self.root/'export').rglob('*'):
            if file.is_file(): self.assertNotIn('PRIVATE_RAW',file.read_text())

    def test_accuracy_memory_keeps_verified_source_offsets_and_code_facts(self):
        trace=Trace(self.root/'memory'); store=ObservationStore(trace,'accuracy'); memory=ExecutionMemory(store,trace)
        text='preamble '*150+'Reference Redwood: 72'
        observation={**store.add(text),'completed':False}
        memory.record('rows = apis.demo.list_items()', 'execution_error', observation)
        result=memory.search('Redwood')['hits'][0]
        self.assertEqual(result['text'],text[result['offset']:result['offset']+600])
        self.assertEqual(memory.state()['execution_ledger'][0]['assigned_names_in_code'],['rows'])
        self.assertEqual(memory.state()['execution_ledger'][0]['status'],'execution_error')
        self.assertEqual(memory.search('missing')['hits'],[])
        self.assertEqual(code_facts('bad (') , ([], []))

    def test_accuracy_profile_preserves_older_evidence_without_reexecuting_cells(self):
        responses=[self.response(args={'code':'rows = apis.demo.list_items()'})]
        responses += [self.response(name='remember_progress', args={'notes':'Observation 1 contains the discovered records.'})]
        responses += [self.response(args={'code':f'print({i})'}) for i in range(6)]
        responses += [self.response(name='search_observations', args={'query':'Redwood'}), self.response(args={'code':'print(2)'})]
        outputs=[{'status':'ok','output':'Redwood 72','completed':False}]+[{'status':'ok','output':str(i),'completed':False} for i in range(6)]+[{'status':'ok','output':'done','completed':True}]
        row,sent,trace=self.run_mock(responses,outputs,profile='accuracy',max_calls=16)
        self.assertEqual(row['status'],'model_completed'); self.assertEqual(row['tool_calls'],10); self.assertEqual(row['execute_calls'],8)
        state=json.loads(self.prompts[-1][1]['content'])['state']
        self.assertGreater(state['older_rounds_omitted'],0)
        self.assertIn('Observation 1',state['model_progress_notes'])
        self.assertEqual(state['execution_ledger'][0]['api_calls_in_code'],['demo.list_items'])
        memory=json.loads((trace.root/'execution-memory.json').read_text(encoding='utf-8'))
        self.assertEqual(len(memory['ledger']),8)

    def test_development_subset_excludes_course_ids(self):
        import sys, types
        root=self.root; (root/'data/datasets').mkdir(parents=True)
        module=types.ModuleType('appworld')
        def load(name):
            if name=='dev': return [prepare_appworld.CONFIG['task_ids'][0],'dev_fixture_1','dev_fixture_2']
            return (root/'data/datasets'/f'{name}.txt').read_text().splitlines()
        module.load_task_ids=load
        with patch.dict(sys.modules,{'appworld':module}):
            dataset,ids=prepare_appworld.development_subset(root,2)
        self.assertEqual(dataset,'capstone_group3_dev2'); self.assertEqual(ids,['dev_fixture_1','dev_fixture_2'])


if __name__=='__main__': unittest.main()
