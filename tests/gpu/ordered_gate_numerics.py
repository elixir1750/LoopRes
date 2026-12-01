"""Compute-only, forced-prefix HF/MiniSGL prefill and cached decode checks."""
import argparse
import json
from pathlib import Path

import torch


def reference(args):
    import loopres.ordered_gate  # register HF config
    from transformers import AutoModelForCausalLM
    from tests.gpu.test_minisgl_baselines import native_cached_top

    torch.manual_seed(8128)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.float32,
                                              attn_implementation='eager').cuda().eval()
    for parameter in model.model.gate.parameters():
        assert parameter.dtype == torch.float32
    prompts=[torch.randint(4,12000,(length,)).tolist() for length in (7,23,61)]
    forced=[torch.randint(4,12000,(16,)).tolist() for _ in prompts]
    sequences=[p+s for p,s in zip(prompts,forced)]
    tops=[]
    with torch.inference_mode():
        for sequence in sequences:
            logits=model(torch.tensor([sequence],device='cuda'),use_cache=False).logits[0].float()
            values,ids=logits.topk(20)
            tops.append(dict(ids=ids.cpu(),values=values.cpu()))
    cached=native_cached_top(model,prompts,forced,3)
    torch.save(dict(checkpoint=str(args.checkpoint),prompts=prompts,forced=forced,sequences=sequences,
                    top=tops,cached_top=cached,effective_layers=model.config.effective_layers),args.output/'reference.pt')
    print('Independent FP32 full-forward and native cached-decode reference written',flush=True)


def compare(args):
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    ref=torch.load(args.output/'reference.pt',map_location='cpu',weights_only=False)
    metrics=[]
    def check(logits,top,mode,request):
        logits=logits.float().cpu()
        delta=(logits.gather(-1,top['ids'])-top['values']).abs()
        assert torch.isfinite(logits).all()
        mean,maximum=delta.mean().item(),delta.max().item()
        assert maximum <= .5,(mode,request,maximum)
        if mode=='prefill':assert mean<=.08,(mode,request,mean)
        selected=logits.argmax(-1)
        for row in (selected!=top['ids'][:,0]).nonzero().flatten().tolist():
            match=(top['ids'][row]==selected[row]).nonzero().flatten()
            assert len(match),(mode,request,'Mini top token outside FP32 top20')
            assert (top['values'][row,0]-top['values'][row,match[0]]).item()<=.25
        metrics.append(dict(mode=mode,request=request,mean=mean,maximum=maximum))
    llm=LLM(ref['checkpoint'],dtype=torch.float16,cache_type='naive',memory_ratio=.3,
            cuda_graph_max_bs=4,max_seq_len_override=65536)
    try:
        for key,value in llm.engine.model.state_dict().items():
            if '.gate.' in key:assert value.dtype==torch.float32,key
        for request,(logits,top) in enumerate(zip(llm.score(ref['sequences']),ref['top'])):
            check(logits,top,'prefill',request)
        active=[None];seen=set();replays=[0]
        original_forward=llm.engine.forward_batch
        original_sample=llm.engine.sampler.sample
        original_replay=llm.engine.graph_runner.replay
        def replay(batch):
            replays[0]+=1
            return original_replay(batch)
        def forward(batch,arguments):
            active[0]=batch
            try:return original_forward(batch,arguments)
            finally:active[0]=None
        def sample(logits,arguments):
            batch=active[0];assert batch is not None
            tokens=[]
            for row,request in enumerate(batch.reqs):
                position=request.cached_len-request.prompt_len
                assert 0<=position<16
                key=(request.uid,position);assert key not in seen;seen.add(key)
                top=ref['cached_top'][request.uid]
                check(logits[row:row+1],{k:v[position:position+1] for k,v in top.items()},'cached_decode',request.uid)
                tokens.append(ref['forced'][request.uid][position])
            return torch.tensor(tokens,device=logits.device,dtype=torch.int64)
        llm.engine.forward_batch=forward;llm.engine.sampler.sample=sample;llm.engine.graph_runner.replay=replay
        try:
            replies=llm.generate(ref['prompts'],SamplingParams(max_tokens=16,ignore_eos=True))
        finally:
            llm.engine.forward_batch=original_forward;llm.engine.sampler.sample=original_sample
            llm.engine.graph_runner.replay=original_replay
        assert len(seen)==48 and replays[0]>0
        for reply,expected in zip(replies,ref['forced']):
            assert reply['token_ids']==expected,(len(reply['token_ids']),len(expected))
        for request in range(3):
            means=[m['mean'] for m in metrics if m['mode']=='cached_decode' and m['request']==request]
            assert len(means)==16 and sum(means)/16<=.08
        # Different output lengths force request turnover with depth state local
        # to each forward. The gate has no request- or token-persistent r buffer.
        lengths=(17,31,53,9,25,43)
        replies=llm.generate((ref['prompts']*2),[SamplingParams(max_tokens=n,ignore_eos=True) for n in lengths])
        assert [len(r['token_ids']) for r in replies]==list(lengths)
        summary=dict(passed=True,reference='independent HF FP32',production_dtype=torch.float16,gate_dtype='float32',
                     forced_cached_positions=len(seen),cuda_graph_replay_calls=replays[0],
                     mixed_length_turnover_outputs=list(lengths),thresholds=dict(mean=.08,maximum=.5,top_margin=.25),metrics=metrics)
        (args.output/'minisgl-validation.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({k:v for k,v in summary.items() if k!='metrics'}),flush=True)
    finally:llm.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['reference','compare'])
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    {'reference':reference,'compare':compare}[args.mode](args)
