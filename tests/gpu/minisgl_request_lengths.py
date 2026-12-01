"""Compute-only checks for offline stop-token accounting, without model execution."""
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

from minisgl.llm.llm import LLM,RequestStatus

results=[]
for ignore in (False,True):
 for last in (2,7):
  model=object.__new__(LLM);model.stop_ids={2}
  model.status_map={0:RequestStatus(uid=0,input_ids=[10],output_ids=[],ignore_eos=ignore)}
  model.offline_send_result([SimpleNamespace(uid=0,next_token=5,finished=False),SimpleNamespace(uid=0,next_token=last,finished=True)])
  expected=[5]+([last] if ignore or last!=2 else [])
  assert model.status_map[0].output_ids==expected
  results.append(dict(ignore_eos=ignore,last_token=last,output=model.status_map[0].output_ids))
model=object.__new__(LLM);model.stop_ids={2}
model.status_map={0:RequestStatus(0,[10],[],True),1:RequestStatus(1,[10],[],False)}
model.offline_send_result([SimpleNamespace(uid=0,next_token=2,finished=True),SimpleNamespace(uid=1,next_token=2,finished=True)])
assert model.status_map[0].output_ids==[2] and model.status_map[1].output_ids==[]
legacy=runpy.run_path(sys.argv[1]);before=object.__new__(legacy['LLM']);before.stop_ids={2}
status=legacy['RequestStatus'](0,[10],[]);status.ignore_eos=True;before.status_map={0:status}
before.offline_send_result([SimpleNamespace(uid=0,next_token=2,finished=True)])
assert before.status_map[0].output_ids==[], 'Expected to reproduce the preserved pre-fix drop'
record=dict(passed=True,cases=results,mixed_request_flags_independent=True,legacy_ignore_eos_drop_reproduced=True)
with Path(sys.argv[2]).open('x') as h:json.dump(record,h,indent=2);h.write('\n')
print(json.dumps(record))
