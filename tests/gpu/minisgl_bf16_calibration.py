"""Compute-only BF16 calibration against native HF batch-shape variability.

FP32 semantic equivalence is required independently. This reports the previous
absolute-logit guard unchanged, and additionally compares the actual truncated
sampling distributions to FP32. Acceptance limits are frozen before execution.
"""
import argparse
import json
from pathlib import Path

import torch


def tops(logits):
    values,ids=logits.float().topk(20)
    return dict(ids=ids.cpu(),values=values.cpu())


def native(args):
    import loopres
    from transformers import AutoModelForCausalLM
    from test_minisgl_baselines import native_cached_top
    ref=torch.load(args.source/'reference.pt',map_location='cpu',weights_only=False)
    model=AutoModelForCausalLM.from_pretrained(ref['checkpoint'],torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2').cuda().eval()
    results=dict(prefill={},cached={})
    with torch.inference_mode():
        full=[]
        for seq in ref['sequences']:
            logits=model(torch.tensor([seq],device='cuda'),use_cache=False).logits[0]
            full.append(tops(logits))
        results['prefill']['batch1']=full
        results['cached']['batch1']=[native_cached_top(model,[p],[f],model.config.pad_token_id or 0)[0]
            for p,f in zip(ref['prompts'],ref['forced'])]
        for bs in (3,4,32):
            indices=[i%3 for i in range(bs)]
            sequences=[ref['sequences'][i] for i in indices];width=max(map(len,sequences))
            ids=torch.full((bs,width),model.config.pad_token_id or 0,device='cuda',dtype=torch.long)
            mask=torch.zeros_like(ids)
            for i,seq in enumerate(sequences):
                ids[i,-len(seq):]=torch.tensor(seq,device='cuda');mask[i,-len(seq):]=1
            positions=mask.cumsum(-1)-1;positions.masked_fill_(mask==0,1)
            logits=model(ids,attention_mask=mask,position_ids=positions,use_cache=False).logits
            results['prefill']['batch'+str(bs)]=[tops(logits[i,-len(ref['sequences'][i]):]) for i in range(3)]
            del logits
            cached=native_cached_top(model,[ref['prompts'][i] for i in indices],
                [ref['forced'][i] for i in indices],model.config.pad_token_id or 0)
            results['cached']['batch'+str(bs)]=cached[:3]
    torch.save(results,args.output/'native-bf16-controls.pt')
    (args.output/'native-control-complete.json').write_text(json.dumps(dict(passed=True,batch_shapes=[1,3,4,32]))+'\n')


def mini(args):
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM
    ref=torch.load(args.source/'reference.pt',map_location='cpu',weights_only=False)
    llm=LLM(ref['checkpoint'],cache_type='naive',memory_ratio=.35,cuda_graph_max_bs=args.batch, dtype=getattr(torch,args.dtype),
        max_running_req=args.batch,max_seq_len_override=65536)
    result=dict(prefill=[],cached=[[] for _ in range(3)],fused_operators=bool(getattr(llm.engine.model,'_use_fused_ops',False)))
    graph_calls=[0];active=[None]
    try:
        if args.batch==4:
            result['prefill']=[tops(logits) for logits in llm.score(ref['sequences'])]
        batch_ids=list(range(3)) if args.batch==4 else [i%3 for i in range(32)]
        original_forward=llm.engine.forward_batch;original_sample=llm.engine.sampler.sample
        original_replay=llm.engine.graph_runner.replay
        seen=set()
        def replay(batch):
            graph_calls[0]+=1
            return original_replay(batch)
        def forward(batch,arguments):
            active[0]=batch
            try:return original_forward(batch,arguments)
            finally:active[0]=None
        def sample(logits,arguments):
            tokens=[]
            for row,req in enumerate(active[0].reqs):
                pos=req.cached_len-req.prompt_len
                assert 0<=pos<16 and (req.uid,pos) not in seen
                seen.add((req.uid,pos))
                if req.uid<3:result['cached'][req.uid].append(tops(logits[row:row+1]))
                tokens.append(ref['forced'][batch_ids[req.uid]][pos])
            return torch.tensor(tokens,device=logits.device,dtype=torch.int64)
        llm.engine.forward_batch=forward;llm.engine.sampler.sample=sample
        llm.engine.graph_runner.replay=replay
        actual=llm.generate([ref['prompts'][i] for i in batch_ids],SamplingParams(max_tokens=16,ignore_eos=True))
        assert [r['token_ids'] for r in actual]==[ref['forced'][i] for i in batch_ids]
        assert len(seen)==16*len(batch_ids) and graph_calls[0]>0
        result['cached']=[{k:torch.cat([r[k] for r in rows]) for k in ('ids','values')} for rows in result['cached']]
        result['forced_requests']=len(batch_ids);result['graph_calls']=graph_calls[0]
        torch.save(result,args.output/('mini-'+args.dtype+'-batch'+str(args.batch)+'.pt'))
    finally:llm.shutdown()


def distribution(row,temperature=.6,top_p=.95):
    values=row['values'].double()/temperature
    probabilities=values.softmax(-1)
    keep=(probabilities.cumsum(-1)-probabilities)<top_p
    probabilities=probabilities*keep;probabilities=probabilities/probabilities.sum(-1,keepdim=True)
    return row['ids'],probabilities


def tvds(candidate,gold):
    ci,cp=distribution(candidate);gi,gp=distribution(gold)
    assert ci.shape==gi.shape and torch.isfinite(cp).all() and torch.isfinite(gp).all()
    # Match probabilities by token identity; zero mass outside each top-k set.
    matches=ci[:,:,None]==gi[:,None,:]
    common=(cp[:,:,None]*matches).sum(1)
    difference=(common-gp).abs().sum(-1)
    missing=(cp*(~matches.any(-1))).sum(-1)
    return .5*(difference+missing)


def stats(rows):
    values=torch.cat(rows)
    return dict(mean=float(values.mean()),p95=float(values.quantile(.95)),maximum=float(values.max()),positions=len(values))


def report(args):
    criteria=json.loads(args.criteria.read_text())
    fp32=torch.load(args.source/'fp32-reference.pt',map_location='cpu',weights_only=False)
    native=torch.load(args.output/'native-bf16-controls.pt',map_location='cpu',weights_only=False)
    candidates={bs:torch.load(args.output/('mini-'+args.dtype+'-batch'+str(bs)+'.pt'),map_location='cpu',weights_only=False) for bs in (4,32)}
    result=dict(passed=True,serving_dtype=args.dtype,criteria=criteria,native={},minisgl={},old_absolute_logit_guard_replaced=False,
        scope='Independent FP32 semantic proof plus production BF16 sampling error calibrated to native HF batch-shape error, not a benchmark score.')
    for mode,key in [('prefill','top'),('cached','cached_top')]:
        gold=fp32[key]
        controls={variant:stats([tvds(row,target) for row,target in zip(rows,gold)]) for variant,rows in native[mode].items()}
        envelope={k:max(row[k] for row in controls.values()) for k in ('mean','p95','maximum')}
        result['native'][mode]=dict(controls=controls,envelope=envelope)
        for bs,candidate in candidates.items():
            if mode=='prefill' and bs==32:continue
            measured=stats([tvds(row,target) for row,target in zip(candidate[mode],gold)])
            limits={k:min(1.,envelope[k]+criteria['sampling_tvd_allowance'][k]) for k in ('mean','p95','maximum')}
            passed=all(measured[k]<=limits[k] for k in limits)
            result['minisgl'][mode+'-batch'+str(bs)]=dict(passed=passed,measured=measured,limits=limits,
                forced_requests=candidate['forced_requests'],cuda_graph_calls=candidate['graph_calls'],fused_operators=candidate['fused_operators'])
            result['passed']=result['passed'] and passed
    with (args.output/'bf16-calibration.json').open('x') as h:json.dump(result,h,indent=2);h.write('\n')
    print(json.dumps(result),flush=True)
    assert result['passed'],'MiniSGL sampling error exceeds frozen native BF16 variability envelope'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['native','mini','report'])
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int,choices=[4,32],default=4)
    p.add_argument('--criteria',type=Path)
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    {'native':native,'mini':mini,'report':report}[a.operation](a)
