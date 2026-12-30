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

    def run_mock(self, responses, outputs, profile='optimized', max_calls=8, max_seconds=30):
        trace=Trace(self.root/'traces'); sent=[]; prompts=[]
        class Worker:
            def __init__(self,*args): pass
            def receive(self,timeout): return {'status':'ready','task':{'instruction':'Synthetic test','supervisor':{}},'public_catalog':{'demo':['login','list_items']}}
            def execute(self,code,timeout): sent.append(code); return outputs.pop(0)
            def close(self): pass
        class Client:
            def __init__(self,*args): self.calls=self.tokenize_calls=0; self.timings=[]
            def chat(self,prompt,**kwargs): prompts.append(prompt); self.calls+=1; return responses.pop(0)
            def total_tokens(self): return self.calls*10
            def snapshot_metrics(self,phase): pass
        args=SimpleNamespace(root=self.root,label='fixture',profile=profile,model='fixture',base_url='http://fixture/v1',
                             max_calls=max_calls,max_tools=max_calls+5,max_seconds=max_seconds,request_timeout=10,max_output_tokens=256)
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

    @staticmethod
    def cell(text, done=False, status='ok'):
        return {'status':status,'output':text,'completed':done}

    def review(self, ids):
        return self.response('review_submission', {'evidence_ids':ids,'checklist':'Compared printed result to the requested count.'})

    def submit(self):
        return self.response(args={'code':'apis.supervisor.complete_task(answer=answer)'})

    def test_guard_stops_identical_replays_before_running_again(self):
        commands=[self.response(),self.response(args={'code':'print( 1 ) # again'})]+[self.response()]*3
        row,sent,trace=self.run_mock(commands,[self.cell('1'),self.cell('1')],profile='guarded')
        self.assertEqual(row['status'],'stalled')
        self.assertEqual((row['llm_calls'],row['tool_calls'],row['execute_calls'],len(sent)),(5,5,2,2))
        self.assertEqual((row['repeat_warnings'],row['deferred_calls'],row['tool_errors']),(1,3,0))
        self.assertIn('loop',json.loads(self.prompts[2][1]['content'])['state']['progress_check'])

    def test_guard_checks_full_observation_and_not_just_length(self):
        outputs=[self.cell('x'*3700+str(i)) for i in range(4)]
        row,sent,_=self.run_mock([self.response()]*4,outputs,profile='guarded',max_calls=4)
        self.assertEqual(len(sent),4)
        self.assertEqual((row['repeat_warnings'],row['deferred_calls']),(0,0))

    def test_guard_alternating_cycle_and_recovery(self):
        a,b=self.response(), self.response(args={'code':'print(2)'})
        calls=[a,b,a,b,a,self.response(args={'code':'answer=3; print(answer)'}),self.review([5]),self.submit()]
        outputs=[self.cell(x) for x in ('1','2','1','2','3')]+[self.cell('done',True)]
        row,sent,trace=self.run_mock(calls,outputs,profile='guarded')
        self.assertEqual(row['status'],'model_completed')
        self.assertEqual((len(sent),row['deferred_calls'],row['submission_reviews']),(6,1,1))
        self.assertEqual([e['period'] for e in trace.events if e['kind']=='repeat_detected'],[2])
        self.assertIsNone(row['official_score'])

    def test_guard_blocks_early_completion_and_mixed_writes(self):
        mixed=self.response(args={'code':'apis.demo.change(); apis.supervisor.complete_task()'})
        calls=[mixed,self.submit(),self.response(),self.review([1]),self.submit()]
        row,sent,trace=self.run_mock(calls,[self.cell('verified'),self.cell('done',True)],profile='guarded')
        self.assertEqual(row['status'],'model_completed')
        self.assertEqual(row['deferred_calls'],2)
        self.assertEqual(sent,['print(1)','apis.supervisor.complete_task(answer=answer)'])

    def test_guard_rejects_invented_failed_and_stale_evidence(self):
        calls=[self.response(),self.review([1]),self.response(),self.review([999]),self.review([2]),
               self.response(args={'code':'print(3)'}),self.submit(),self.review([2]),self.review([2,3]),self.submit()]
        row,sent,_=self.run_mock(calls,[self.cell('bad',status='execution_error'),self.cell('2'),
                                self.cell('3'),self.cell('done',True)],profile='guarded',max_calls=10)
        self.assertEqual((row['submission_reviews'],row['deferred_calls'],row['tool_errors']),(2,1,4))
        self.assertEqual(row['status'],'model_completed')

    def test_guard_review_is_not_submission(self):
        row,sent,_=self.run_mock([self.response(),self.review([1])],[self.cell('1')],profile='guarded',max_calls=2)
        self.assertEqual(row['status'],'budget_exhausted')
        self.assertFalse(row['completed_api'])
        self.assertEqual(row['submission_reviews'],1)

    def test_guard_older_variable_index_maintained_without_notes(self):
        calls=[self.response(args={'code':f'v{i} = {i}'}) for i in range(12)]
        row,_,_=self.run_mock(calls,[self.cell('') for i in calls],profile='guarded',max_calls=12)
        state=json.loads(self.prompts[-1][1]['content'])['state']
        self.assertEqual(state['earlier_references'],[[1,['v0'],[]]])
        self.assertEqual(row['repeat_warnings'],0)

    def test_guard_dev_selection_uses_distinct_scenarios(self):
        import sys, types
        root=self.root; (root/'data/datasets').mkdir(parents=True)
        module=types.ModuleType('appworld')
        def load(name):
            if name=='dev': return [prepare_appworld.CONFIG['task_ids'][0].rsplit('_',1)[0]+'_99','a_1','a_2','b_1','c_1']
            return (root/'data/datasets'/f'{name}.txt').read_text().splitlines()
        module.load_task_ids=load
        with patch.dict(sys.modules,{'appworld':module}):
            dataset,ids=prepare_appworld.development_subset(root,3,distinct=True)
        self.assertEqual(dataset,'capstone_group3_devmix3')
        self.assertEqual(ids,['a_1','b_1','c_1'])

    def test_guard_legacy_profiles_remain_ungated(self):
        for profile in ('baseline','optimized','accuracy'):
            row,sent,_=self.run_mock([self.submit()],[self.cell('done',True)],profile=profile)
            self.assertEqual(row['status'],'model_completed')
            self.assertNotIn('deferred_calls',row)

    def combined(self, ids, code='apis.supervisor.complete_task(answer=answer)'):
        return self.response('review_and_submit',{'code':code, 'evidence_ids':ids,
                             'checklist':'Compared computed result with the requested count and scope.'})

    def test_adaptive_last_request_can_review_and_submit_real_cell(self):
        calls=[self.response(args={'code':'answer=4; print(answer)'}),self.combined([1])]
        row,sent,trace=self.run_mock(calls,[self.cell('4'),self.cell('done',True)],profile='adaptive',max_calls=2)
        self.assertEqual(row['status'],'model_completed')
        self.assertEqual(sent[-1],'apis.supervisor.complete_task(answer=answer)')
        self.assertEqual((row['submission_reviews'],row['combined_submissions'],row['execute_calls']),(1,1,2))
        self.assertEqual((row['llm_calls'],row['tool_calls']),(2,2))
        self.assertIsNone(row['official_score'])
        state=json.loads(self.prompts[-1][1]['content'])['state']['budget_plan']
        self.assertEqual((state['turns_available_at_most'],state['last_cell_id']),(1,1))

    def test_adaptive_rejects_mixed_side_effects_and_missing_evidence(self):
        calls=[self.response(),self.combined([99]),self.combined([1],'apis.demo.change(); apis.supervisor.complete_task()'),
               self.combined([1],'apis.supervisor.complete_task(answer=apis.demo.change())'),
               self.combined([1],'print(5)'),self.combined([1])]
        row,sent,_=self.run_mock(calls,[self.cell('1'),self.cell('done',True)],profile='adaptive',max_calls=6)
        self.assertEqual(row['tool_errors'],4)
        self.assertEqual(sent,['print(1)','apis.supervisor.complete_task(answer=answer)'])
        self.assertEqual(row['submission_reviews'],1)

    def test_adaptive_no_completion_on_valid_review_alone(self):
        row,sent,_=self.run_mock([self.response(),self.combined([1])],
                  [self.cell('1'),self.cell('bad answer',status='execution_error')],profile='adaptive',max_calls=2)
        self.assertEqual(row['status'],'budget_exhausted')
        self.assertFalse(row['completed_api'])
        self.assertEqual(row['tool_errors'],1)
        self.assertEqual(row['combined_submissions'],1)

    def test_adaptive_never_replays_a_truncated_submission(self):
        cut=self.combined([1],'apis.supervisor.complete_task(answer=999)')
        cut['choices'][0]['finish_reason']='length'
        calls=[self.response(),cut,self.combined([1])]
        row,sent,_=self.run_mock(calls,[self.cell('1'),self.cell('done',True)],profile='adaptive',max_calls=3)
        self.assertEqual((row['truncated_requests'],row['resumed_after_length'],row['combined_submissions']),(1,1,1))
        self.assertNotIn('999',str(sent))
        self.assertNotIn('999',str(self.prompts[-1]))
        self.assertEqual(row['submission_reviews'],1)

    def test_adaptive_early_cut_activates_recovery_without_extra_budget(self):
        from harness.appworld_adaptive import BudgetPlan
        trace=Trace(self.root/'budgets')
        plan=BudgetPlan(trace)
        plan.update(48,72,3600,1)
        self.assertFalse(plan.active)
        plan.cut()
        plan.update(47,72,3100,2)
        self.assertTrue(plan.active)
        self.assertEqual(trace.events[-1]['status'],'length')
        plan.progress('read_observation','ok',2)
        plan.progress('execute_python','execution_error',3)
        self.assertTrue(plan.recovering)
        plan.progress('execute_python','ok',4)
        self.assertFalse(plan.recovering)
        self.assertEqual(trace.events[-1]['kind'],'resume_after_length')

    def test_adaptive_time_or_calls_activate_once(self):
        from harness.appworld_adaptive import BudgetPlan
        for calls,tools,seconds in [(12,64,1000),(22,12,1000),(28,42,299)]:
            trace=Trace(self.root/'time')
            plan=BudgetPlan(trace)
            plan.update(calls,tools,seconds,1)
            plan.update(1,1,10,2)
            self.assertEqual(len(trace.events),1)
            self.assertEqual(trace.events[0]['step'],1)

    def test_adaptive_keeps_ordinary_review_and_submit(self):
        calls=[self.response(),self.review([1]),self.submit()]
        row,sent,_=self.run_mock(calls,[self.cell('1'),self.cell('done',True)],profile='adaptive',max_calls=3)
        self.assertEqual(row['combined_submissions'],0)
        self.assertTrue(row['completed_api'])

    def test_adaptive_and_guarded_share_initial_prompt_with_normal_budget(self):
        outputs=[self.cell('printed'),self.cell('done',True)]
        # Force the early time budget above the phase threshold in both runs.
        self.run_mock([self.response(),self.review([1]),self.submit()],list(outputs),profile='guarded',max_calls=48,max_seconds=3600)
        before=self.prompts
        row,_,_=self.run_mock([self.response(),self.review([1]),self.submit()],outputs,profile='adaptive',max_calls=48,max_seconds=3600)
        self.assertEqual(self.prompts,before)
        self.assertEqual(row['budget_phases'],0)

    def test_documented_catalog_and_authentication_recovery(self):
        requests=[self.response('list_available_apis',{'app':'demo'}),
                  self.response(args={'code':"print(apis.api_docs.show_api_doc(app_name='demo',api_name='login'))"}),
                  self.response(args={'code':'print(apis.demo.list_items())'}),
                  self.response(args={'code':'print(apis.demo.list_items(access_token=token))'}),
                  self.combined([3])]
        row,sent,_=self.run_mock(requests,[self.cell('doc'),self.cell('Response status code is 401',status='execution_error'),
                 self.cell('verified'),self.cell('done',True)],profile='documented',max_calls=5)
        state=json.loads(self.prompts[3][1]['content'])['state']
        self.assertEqual(state['api_document_observations'],{'demo.login':1})
        self.assertIn('authentication',state['last_api_error']['hint'])
        self.assertEqual(row['status'],'model_completed')
        self.assertEqual(row['execute_calls'],4)
        self.assertEqual(row['tool_errors'],1)

    def test_guard_batch_logs_grades_exports_and_refuses_overwrite(self):
        import tarfile
        from evaluation import run_guarded as runner
        repo=self.root/'repo'; root=self.root/'world'
        for profile,stage,dataset,size in [('guarded','dev','capstone_group3_devmix3',3),
                ('guarded','course',prepare_appworld.CONFIG['dataset'],5),('adaptive','dev','capstone_group3_devmix3',3),
                ('adaptive','course',prepare_appworld.CONFIG['dataset'],5)]:
            calls=[]
            def command(cmd,log):
                calls.append(cmd)
                if len(calls)==1:
                    label=cmd[cmd.index('--label')+1]
                    directory=repo/'runs'/label
                    directory.mkdir(parents=True)
                    (directory/'summary.json').write_text(json.dumps({'dataset':dataset,'tasks_attempted':size,'status_counts':{}}))
                    (directory/'tasks.jsonl').write_text('')
                    (directory/'secret.txt').write_text('RAW')
                else:
                    label=cmd[2]
                    grades=root/'experiments/outputs'/label/'evaluations'
                    grades.mkdir(parents=True)
                    ids=prepare_appworld.CONFIG['task_ids'] if stage=='course' else ['a_1','b_1','c_1']
                    summary=repo/'runs'/label/'summary.json'
                    summary.write_text(json.dumps({'dataset':dataset,'task_ids':ids}))
                    if stage=='dev':
                        (root/'data/datasets').mkdir(parents=True,exist_ok=True)
                        (root/'data/datasets'/(dataset+'.txt')).write_text(chr(10).join(ids))
                    (grades/(dataset+'.json')).write_text(json.dumps({'aggregate':{},'individual':{i:{'success':False} for i in ids}}))
            with patch.object(runner,'REPO',repo),patch.object(runner,'logged',side_effect=command), \
                 patch.object(runner.shutil,'which',return_value='appworld'),patch.object(runner,'urlopen') as model,redirect_stdout(io.StringIO()):
                model.return_value.__enter__.return_value.read.return_value='{"data":[{"id":"group3-desktop-fp8"}]}'
                runner.batch(stage,root,'r1',profile)
                with self.assertRaises(FileExistsError): runner.batch(stage,root,'r1',profile)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[1][3],dataset)
            label=calls[1][2]
            self.assertEqual(calls[0][calls[0].index('--profile')+1],profile)
            self.assertEqual(label,'appworld-'+profile+('-dev' if stage=='dev' else '')+'-r1')
            with tarfile.open(repo/(label+'-results.tar.gz')) as package:
                self.assertIn('runs/'+label+'-export/official-results.json',package.getnames())
                self.assertFalse(any('secret' in n for n in package.getnames()))


if __name__=='__main__': unittest.main()
