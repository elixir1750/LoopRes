"""Compute-only FP32 semantic check, using an independent dense attention oracle.

The dense backend is test-local. Production inference continues to use paged
FlashInfer attention and CUDA graphs, validated separately in BF16.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch


def native(args):
    import loopres
    from transformers import AutoModelForCausalLM
    from test_minisgl_baselines import native_cached_top
    ref = torch.load(args.directory/'reference.pt', map_location='cpu', weights_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(ref['checkpoint'], torch_dtype=torch.float32,
        attn_implementation='eager').cuda().eval()
    tops=[]
    with torch.inference_mode():
        for seq in ref['sequences']:
            logits=model(torch.tensor([seq],device='cuda'),use_cache=False).logits[0]
            values,ids=logits.topk(20)
            tops.append(dict(ids=ids.cpu(),values=values.cpu()))
    cached=native_cached_top(model,ref['prompts'],ref['forced'],model.config.pad_token_id or 0)
    torch.save(dict(top=tops,cached_top=cached),args.directory/'fp32-reference.pt')


def mini(args):
    from minisgl.attention import BaseAttnBackend, BaseAttnMetadata, SUPPORTED_ATTENTION_BACKENDS
    from minisgl.core import SamplingParams, get_global_ctx
    from minisgl.llm import LLM

    @dataclass
    class Metadata(BaseAttnMetadata):
        last: torch.Tensor
        def get_last_indices(self,bs): return self.last[:bs]

    class Dense(BaseAttnBackend):
        def __init__(self,config):
            self.config=config
            self.ctx=get_global_ctx()
        def prepare_metadata(self,batch):
            offsets=torch.tensor([r.extend_len for r in batch.padded_reqs],device='cuda').cumsum(0)-1
            batch.attn_metadata=Metadata(offsets)
        def forward(self,q,k,v,layer_id,batch):
            self.ctx.kv_cache.store_kv(k,v,batch.out_loc,layer_id)
            heads=self.config.num_kv_heads
            dim=self.config.head_dim
            keys=self.ctx.kv_cache.k_cache(layer_id).reshape(-1,heads,dim)
            vals=self.ctx.kv_cache.v_cache(layer_id).reshape(-1,heads,dim)
            outputs=[];offset=0
            for req in batch.reqs:
                count=req.extend_len
                loc=self.ctx.page_table[req.table_idx,:req.device_len].long()
                kh=keys[loc].transpose(0,1).unsqueeze(0)
                vh=vals[loc].transpose(0,1).unsqueeze(0)
                groups=q.shape[1]//heads
                kh=kh.repeat_interleave(groups,dim=1)
                vh=vh.repeat_interleave(groups,dim=1)
                qh=q[offset:offset+count].transpose(0,1).unsqueeze(0)
                scores=torch.matmul(qh,kh.transpose(-1,-2))*dim**-.5
                positions=batch.positions[offset:offset+count]
                future=torch.arange(len(loc),device=q.device)[None,:]>positions[:,None]
                scores=scores.masked_fill(future[None,None,:,:],-torch.inf)
                prob=torch.softmax(scores,dim=-1,dtype=torch.float32)
                result=torch.matmul(prob,vh)[0].transpose(0,1)
                outputs.append(result);offset+=count
            return torch.cat(outputs)
        def init_capture_graph(self,*a,**k): raise AssertionError('Dense oracle never captures graphs')
        def prepare_for_capture(self,*a,**k): raise AssertionError('Dense oracle never captures graphs')
        def prepare_for_replay(self,*a,**k): raise AssertionError('Dense oracle never replays graphs')

    SUPPORTED_ATTENTION_BACKENDS.register('reference_fp32')(Dense)
    ref=torch.load(args.directory/'reference.pt',map_location='cpu',weights_only=False)
    gold=torch.load(args.directory/'fp32-reference.pt',map_location='cpu',weights_only=False)
    torch.backends.cuda.matmul.allow_tf32=False
    llm=LLM(ref['checkpoint'],dtype=torch.float32,attention_backend='reference_fp32',
        cuda_graph_max_bs=0,num_page_override=1024,max_seq_len_override=512,
        max_running_req=8,cache_type='naive')
    records=[]
    def check(value,expected,mode,request):
        value=value.float().cpu()
        selected=value.gather(-1,expected['ids'])
        torch.testing.assert_close(selected,expected['values'],atol=2e-4,rtol=1e-4)
        delta=(selected-expected['values']).abs()
        records.append(dict(mode=mode,request=request,positions=len(value),mean=float(delta.mean()),maximum=float(delta.max())))
    try:
        for i,logits in enumerate(llm.score(ref['sequences'])):
            check(logits,gold['top'][i],'full',i)
        active=[None];seen=set()
        original_forward=llm.engine.forward_batch;original_sample=llm.engine.sampler.sample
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
                expected={k:v[pos:pos+1] for k,v in gold['cached_top'][req.uid].items()}
                check(logits[row:row+1],expected,'cached',req.uid)
                tokens.append(ref['forced'][req.uid][pos])
            return torch.tensor(tokens,device=logits.device,dtype=torch.int64)
        llm.engine.forward_batch=forward;llm.engine.sampler.sample=sample
        replies=llm.generate(ref['prompts'],SamplingParams(max_tokens=16,ignore_eos=True))
        assert [r['token_ids'] for r in replies]==ref['forced'] and len(seen)==48
        result=dict(passed=True,atol=2e-4,rtol=1e-4,semantics='FP32 full and paged cached decode vs independent native eager HF',
            production_attention_tested_here=False,records=records)
        (args.directory/'fp32-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:llm.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['native','mini'])
    p.add_argument('--directory',type=Path,required=True)
    a=p.parse_args()
    {'native':native,'mini':mini}[a.operation](a)
