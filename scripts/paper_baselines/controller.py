"""Login-only exact-job controller: paper SFT -> full MiniSGL evaluations.

No model or dataset access, no implicit retries, no worker imports from shared infra.
"""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,math,os,subprocess,sys,time

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 root=Path(sys.argv[1]).resolve();cfg=json.loads((root/'inputs/config.json').read_text());out=root/'outputs'
 for rel,value in json.loads((root/'inputs/manifest.json').read_text()).items():assert sha(root/'inputs'/rel)==value
 assert cfg['role']=='login-control-only'
 assert len(cfg['evaluations'])==2 and {(x['baseline'],x['step']) for x in cfg['evaluations']}=={('huginn',12000),('ouro',12000)}
 assert not any(x.get('submission_disabled') for x in cfg['evaluations']), 'Evaluation intents must be refrozen for the next training attempt'
 lock=os.open(out/'controller.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644);os.write(lock,str(os.getpid()).encode());os.close(lock)
 state={'pid':os.getpid(),'phase':'watching_training_and_full_evaluations','parents':{},'evaluations':{r['baseline']+'-'+str(r['step']):dict(r,phase='waiting_for_checkpoint') for r in cfg['evaluations']}}
 def save():
  state['updated_at']=now();p=out/'state.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'state.json')
 def event(action,**detail):
  row=dict(time=now(),action=action,**detail)
  with (out/'events.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 def control(attempt,op):
  r=subprocess.run([sys.executable,'-B',str(attempt/'evidence/control.py'),op],capture_output=True,text=True,timeout=210 if op=='submit' else 55)
  assert r.returncode==0,'Control operation failed; consult preserved exact attempt ledger'
  x=json.loads(r.stdout);assert x['ok'];return x['result']
 def proof(parent,step,kind,status):
  assert step==12000, 'Only final checkpoints are evaluated under the rolling policy'
  cp=parent/'outputs/train'/f'checkpoint-{step}';tp=cp/'trainer.json';mp=parent/'outputs/train/train-metrics.jsonl'
  if not tp.is_file() or not mp.is_file():return None
  with mp.open('rb') as h:h.seek(max(0,mp.stat().st_size-16384));lines=h.read().splitlines(keepends=True)
  complete=[x for x in lines[1:] if x.endswith(b'\n')]
  if not complete:return None
  last=json.loads(complete[-1]);assert all(math.isfinite(x) for x in last.values())
  if last['step']<step:return None
  tr=json.loads(tp.read_text());al=tr['alignment'];assert tr['step']==step
  for k,v in dict(world=8,seed=42,epochs=1,max_steps=12000,sample_length=16384,per_device_train_batch_size=1,gradient_accumulation_steps=2).items():assert al[k]==v,k
  assert al['train']==str(Path(cfg['workspace'])/'data/Qwen3-8B-16k/train')
  if not (cp/'model.safetensors').is_file() or not (cp/'state/.metadata').is_file():return None
  if not all((cp/f'state/rng-{i}.pt').is_file() for i in range(8)):return None
  if step==12000:
   if status!='succeeded' or not (parent/'outputs/SUCCESS').is_file():return None
   if json.loads((parent/'outputs/exit.json').read_text())['exit_code']!=0:return None
   summary=json.loads((parent/'outputs/formal-training-complete.json').read_text())
   assert summary['training_passed'] and summary['actual_updates']==12000 and summary['teacher']=='Qwen3-8B'
  pc=json.loads((parent/'inputs/config.json').read_text());assert pc['baseline']==kind
  return dict(verified_at=now(),training_attempt=str(parent),parent_job_id=pc['job_name'],parent_status=status,baseline=kind,checkpoint_step=step,checkpoint=str(cp),trainer_sha256=sha(tp),last_logged_step=last['step'],world_size=8,all_eight_rng_states_present=True,sharded_state_metadata_present=True,full_training_complete_claimed=step==12000,full_reproduction_complete=False)
 save();event('started',pid=os.getpid(),scope='exact-job scheduling and metadata only',automatic_retries=False)
 if cfg.get('training_validation_attempt'):
  validation=Path(cfg['training_validation_attempt'])
  state['phase']='waiting_for_dhw_storage_and_rotation_validation';save()
  while True:
   try:
    result=control(validation,'get-job');status=result['status']
   except Exception as e:
    status='observation_unknown';event('validation_observation_unknown',error=type(e).__name__)
   state['training_validation']=dict(attempt=str(validation),status=status,observed_at=now());save()
   if status in ['failed','stopped']:
    state['phase']='validation_failed_no_training_submitted';save();return
   if status=='succeeded':
    vo=validation/'outputs'
    assert (vo/'SUCCESS').is_file() and json.loads((vo/'exit.json').read_text())['exit_code']==0
    summary=json.loads((vo/'checkpoint-rotation-validation.json').read_text())
    assert summary['passed'] and summary['unit_test_cases']>=18 and summary['save_reload_resume_both_baselines']
    assert summary['dhw_compute_write_verified'] and summary['interrupted_save_recovery_both_baselines']
    storage=json.loads((vo/'storage-ready.json').read_text())
    assert storage['passed'] and storage['runtime_logging_capacity_verified'] and storage['all_worker_outputs_on_dhw']
    assert storage['checkpoint_policy']==dict(save_steps=1000,save_total_limit=1,publish_before_delete=True)
    source_checks={}
    for baseline,parent_name in cfg['training_attempts'].items():
     parent=Path(parent_name);pc=json.loads((parent/'inputs/config.json').read_text())
     assert pc['storage_attempt']==pc['validation_attempt']==str(validation)
     for rel,expected in summary['source_sha256'].items():assert sha(parent/'inputs/project'/rel)==expected,rel
     source_checks[baseline]=summary['source_sha256']
    receipt=dict(passed=True,verified_at=now(),scheduler_status=status,worker_exit_code=0,unit_test_cases=summary['unit_test_cases'],storage_ready_sha256=sha(vo/'storage-ready.json'),rotation_summary_sha256=sha(vo/'checkpoint-rotation-validation.json'),sources_matching_formal_attempts=source_checks,formal_training_complete=False)
    with (root/'evidence/dhw-rotation-validation-verification.json').open('x') as h:json.dump(receipt,h,indent=2);h.write('\n')
    event('dhw_and_rotation_validation_passed',unit_test_cases=summary['unit_test_cases']);break
   time.sleep(cfg['poll_seconds'])
  state['phase']='submitting_formal_training_once';save()
  for baseline,parent_name in cfg['training_attempts'].items():
   parent=Path(parent_name);expected=json.loads((parent/'inputs/config.json').read_text())['job_name']
   lane=dict(job_id=expected,phase='submit_indeterminate');state['parents'][baseline]=lane;save()
   assert not (parent/'evidence/submit-request.json').exists(),'No repeat formal submission'
   try:
    result=control(parent,'submit');assert result['job_id']==expected
    lane.update(phase='submitted',status='submitted');event('formal_training_submitted',baseline=baseline,job_id=expected)
   except Exception as e:
    event('formal_submit_indeterminate_reconcile_once',baseline=baseline,error=type(e).__name__)
    result=control(parent,'get-job')
    if result.get('job_id')!=expected or result.get('status') not in ['queued','running','succeeded','failed','stopped']:
     state['phase']='formal_submission_indeterminate_requires_review';save();return
    lane.update(phase='submitted',status=result['status'])
   save()
  state['phase']='watching_training_and_full_evaluations';save()
 while True:
  observed={}
  for kind,name in cfg['training_attempts'].items():
   p=Path(name)
   try:
    r=control(p,'get-job');observed[kind]=r['status'];state['parents'][kind]=dict(job_id=r['job_id'],status=r['status'],observed_at=now())
   except Exception as e:state['parents'][kind]=dict(status='observation_unknown',observed_at=now());event('observation_unknown',baseline=kind,error=type(e).__name__)
  allocation=all(observed.get(k) in ['running','succeeded'] for k in cfg['training_attempts'])
  for label,lane in state['evaluations'].items():
   parent=Path(cfg['training_attempts'][lane['baseline']]);attempt=Path(lane['attempt']);status=observed.get(lane['baseline'])
   if lane['phase']=='waiting_for_checkpoint':
    if status in ['failed','stopped']:
     lane.update(phase='parent_terminal_no_submission',parent_status=status);event('parent_terminal',label=label,status=status)
     continue
    if status!='succeeded':continue
    try:
     evidence=proof(parent,lane['step'],lane['baseline'],status)
     if evidence is None:continue
     with (attempt/'evidence/checkpoint-ready-proof.json').open('x') as h:json.dump(evidence,h,indent=2);h.write('\n')
     lane['phase']='submit_indeterminate';save()
     assert not (attempt/'evidence/submit-request.json').exists(),'No repeat submission'
     try:
      r=control(attempt,'submit');assert r['job_id']==lane['job_id'];lane['phase']='submitted';event('evaluation_submitted',label=label,job_id=r['job_id'])
     except Exception as e:
      event('submit_indeterminate_reconcile_once',label=label,error=type(e).__name__)
      r=control(attempt,'get-job')
      if r['job_id']==lane['job_id'] and r['status'] in ['queued','running','succeeded','failed','stopped']:lane['phase']='submitted'
    except Exception as e:
     lane['phase']='gate_or_submit_error_no_retry';event('gate_error',label=label,error=type(e).__name__)
   if lane['phase']=='submitted':
    try:
     r=control(attempt,'get-job');lane.update(status=r['status'],observed_at=now())
     if r['status'] in ['failed','stopped']:
      lane['phase']='evaluation_terminal_failure';event('evaluation_failed',label=label,status=r['status'])
     elif r['status']=='succeeded':
      if not (attempt/'outputs/SUCCESS').is_file():continue
      assert json.loads((attempt/'outputs/exit.json').read_text())['exit_code']==0
      summary=json.loads((attempt/'outputs/checkpoint-benchmarks-complete.json').read_text())
      assert summary['passed'] and summary['backend']=='minisgl' and summary['teacher']=='Qwen3-8B'
      assert summary['requested_sample_slots']==4187
      assert len(summary['scores'])==7
      lane.update(phase='complete',scores=summary['scores'],summary_sha256=sha(attempt/'outputs/checkpoint-benchmarks-complete.json'));event('evaluation_complete',label=label,scores=summary['scores'])
    except Exception as e:event('evaluation_observation_or_artifact_unknown',label=label,error=type(e).__name__)
  save()
  if all(x['phase'] not in ['waiting_for_checkpoint','submitted','submit_indeterminate'] for x in state['evaluations'].values()):break
  if any(x['phase']=='submit_indeterminate' for x in state['evaluations'].values()):
   state['phase']='submission_indeterminate_requires_review';save();return
  time.sleep(cfg['poll_seconds'])
 passed=all(x['phase']=='complete' for x in state['evaluations'].values())
 state['phase']='complete' if passed else 'terminal_incomplete';save()
 (out/'controller-exit.json').write_text(json.dumps(dict(finished_at=now(),passed=passed),indent=2)+'\n')
 if passed:
  (out/'pipeline-complete.json').write_text(json.dumps(dict(passed=True,teacher='Qwen3-8B',global_batch=16,actual_updates=12000,evaluations=state['evaluations'],finished_at=now()),indent=2)+'\n')
 event('controller_finished',passed=passed)
if __name__=='__main__':main()
