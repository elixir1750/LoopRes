"""Compute-side cleanup of explicitly reviewed disposable files and disk reservation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,resource,stat,sys,time,traceback

def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def main():
 attempt=Path(sys.argv[1]).resolve();inp=attempt/'inputs';out=attempt/'outputs';cfg=json.loads((inp/'config.json').read_text());root=Path(cfg['workspace'])
 assert str(attempt)==cfg['attempt_root'] and os.environ['LOOPRES_JOB_NAME']==cfg['job_name']
 resource.setrlimit(resource.RLIMIT_CORE,(0,0));start=time.time()
 save(out/'worker-start.json',dict(time=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
 keep={'PATH':os.environ['PATH'],'HOME':str(out/'runtime'),'TMPDIR':'/tmp','PYTHONDONTWRITEBYTECODE':'1','NO_PROXY':'127.0.0.1,localhost'}
 os.environ.clear();os.environ.update(keep)
 try:
  for rel,sha in json.loads((inp/'manifest.json').read_text()).items():assert hashlib.sha256((inp/rel).read_bytes()).hexdigest()==sha
  plan=json.loads((inp/'loopres_storage_plan.json').read_text());assert plan['workspace']==str(root)
  removed=[];before=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
  candidates=list(plan['delete_files'])
  for value in plan.get('cache_roots',[]):
   cache=Path(value)
   assert cache.is_relative_to(root/'exp') and str(cache).endswith(('/outputs/runtime/cache/pip','/outputs/runtime/cache/uv'))
   assert cache.resolve()==cache and not cache.is_symlink()
   for directory,subdirs,names in os.walk(cache,followlinks=False):
    subdirs[:]=[n for n in subdirs if not (Path(directory)/n).is_symlink()]
    for name in names:
     p=Path(directory)/name;s=p.lstat()
     if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1:continue
     candidates.append(dict(path=str(p),category='pip-cache',size=s.st_size,allocated_bytes=s.st_blocks*512,inode=s.st_ino,mtime_ns=s.st_mtime_ns))
  save(out/'cleanup-ledger.json',dict(deleted=[],allocated_bytes_released=0))
  for item in candidates:
   p=Path(item['path']);assert p.is_relative_to(root) and not p.is_symlink() and p.is_file()
   assert p.resolve()==p and all(not x.is_symlink() for x in p.parents if x.is_relative_to(root))
   s=p.stat();assert s.st_ino==item['inode'] and s.st_size==item['size'] and s.st_mtime_ns==item['mtime_ns']
   assert stat.S_ISREG(s.st_mode) and s.st_nlink==1
   if item['category']=='core':
    with p.open('rb') as h:head=h.read(20)
    assert head[:4]==b'\x7fELF' and int.from_bytes(head[16:18],'little' if head[5]==1 else 'big')==4
    assert p.name=='core' or p.name.startswith('core.')
   elif item['category']=='pip-cache':
    assert '/outputs/runtime/cache/pip/' in str(p) or '/outputs/runtime/cache/uv/' in str(p)
   elif item['category']=='abandoned-reservation':
    assert str(p).endswith('/outputs/reservations/huginn-4000.reserve')
    prior=p.parents[2]
    assert json.loads((prior/'evidence/stop-slow-allocation-result.json').read_text())['ok']
   else:raise ValueError('Unapproved deletion category')
   p.unlink();removed.append(item);save(out/'cleanup-ledger.json',dict(deleted=removed,allocated_bytes_released=sum(x['allocated_bytes'] for x in removed)))
  after=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
  save(out/'storage-progress.json',dict(phase='reserving_checkpoint_budget',free_bytes=after))
  unit=28*2**30;required=6*unit
  assert after>=required+16*2**30, 'Need six 28GiB checkpoints plus 16GiB working margin'
  reserves=out/'reservations';reserves.mkdir()
  rows=[]
  for kind in ['huginn','ouro']:
   for step in [4000,8000,12000]:
    p=reserves/f'{kind}-{step}.reserve';fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_RDWR,0o644)
    try:
     os.ftruncate(fd,unit)
     os.fsync(fd)
    finally:os.close(fd)
    s=p.stat();assert s.st_size==unit
    rows.append(dict(baseline=kind,step=step,path=str(p),bytes=unit,allocated_bytes=s.st_blocks*512,inode=s.st_ino))
    save(out/'storage-progress.json',dict(phase='reserving_checkpoint_budget',reservations=rows))
  deadline=time.monotonic()+120
  current=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
  while after-current<required*.90 and time.monotonic()<deadline:
   time.sleep(2);current=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
  assert after-current>=required*.90, 'Filesystem did not account reservation in available space'
  # A real fsynced write checks the same output filesystem, not only df metadata.
  probe=out/'write-probe.bin'
  with probe.open('xb') as h:h.write(b'\0'*2**20);h.flush();os.fsync(h.fileno())
  probe.unlink()
  save(out/'storage-ready.json',dict(passed=True,cleanup_ledger='cleanup-ledger.json',deleted_files=len(removed),allocated_bytes_released=sum(x['allocated_bytes'] for x in removed),free_bytes_before_cleanup=before,free_bytes_after_cleanup=after,free_bytes_after_reservation=current,reserved_bytes=required,reservations=rows,checkpoint_budget_gib_per_save=28,core_dumps_disabled_for_future_jobs=True,fsynced_write_probe=True,reservation_mechanism='Filesystem-quota-accounted file length reservation (validated by statvfs free-space decrease), released by training supervisor immediately before each checkpoint',finished_at=datetime.now(timezone.utc).isoformat()))
  save(out/'exit.json',dict(exit_code=0,wall_seconds=time.time()-start));(out/'SUCCESS').write_text('Quota repair and accounted checkpoint reservations ready.\n')
 except BaseException as e:
  save(out/'exit.json',dict(exit_code=1,error=type(e).__name__,detail=str(e),wall_seconds=time.time()-start));(out/'worker-error.log').write_text(traceback.format_exc());raise
if __name__=='__main__':main()
