"""Measure fixed-workload HF and continuous-batched MiniSGL inference on compute.

This is a throughput microbenchmark, not an accuracy benchmark. Both backends
use identical prompt token IDs, per-request seeds and fixed non-EOS output
budgets. Production evaluations retain their original EOS and 32768-token limit.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch


def prompts_from_data(args):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint)
    prompts=[]
    with args.prompts.open() as handle:
        for line in handle:
            problem=json.loads(line)['problem']
            text=tokenizer.apply_chat_template([dict(role='user',content=problem)],tokenize=False,add_generation_prompt=True)
            prompts.append(tokenizer(text,add_special_tokens=False).input_ids)
            if len(prompts)==args.requests:break
    assert len(prompts)==args.requests
    return tokenizer,prompts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['hf','minisgl'],required=True)
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--requests',type=int,default=32)
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--max-running',type=int,default=32)
    p.add_argument('--require-finite-logits',action='store_true')
    args=p.parse_args()
    assert args.tokens>0 and args.requests>0 and args.batch_size>0 and args.max_running>0
    if args.backend=='hf' and args.dtype!='bfloat16':
        p.error('HF comparison uses the existing BF16 baseline')
    tokenizer,prompts=prompts_from_data(args)
    sampling=dict(temperature=.6,top_p=.95,top_k=20)
    loading_started=time.monotonic()
    graph_calls=[0];decode_sizes=set();finite_checks=[0]
    if args.backend=='hf':
        import loopres
        from transformers import AutoModelForCausalLM,LogitsProcessorList
        from scripts.serve_hf import SeededSampling
        model=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2').cuda().eval()
        pad=tokenizer.eos_token_id
        @torch.inference_mode()
        def generate(data,budget):
            replies=[]
            for begin in range(0,len(data),args.batch_size):
                batch=data[begin:begin+args.batch_size];width=max(map(len,batch))
                ids=torch.full((len(batch),width),pad,device='cuda',dtype=torch.long)
                mask=torch.zeros_like(ids)
                for i,prompt in enumerate(batch):
                    ids[i,-len(prompt):]=torch.tensor(prompt,device='cuda');mask[i,-len(prompt):]=1
                settings=copy.deepcopy(model.generation_config)
                settings.do_sample=False;settings.num_beams=1
                settings.temperature=1.;settings.top_p=1.;settings.top_k=0
                settings.eos_token_id=None;settings.pad_token_id=pad
                settings.max_new_tokens=budget;settings.use_cache=True
                settings.repetition_penalty=1.;settings.no_repeat_ngram_size=0
                generated=model.generate(input_ids=ids,attention_mask=mask,generation_config=settings,
                    logits_processor=LogitsProcessorList([SeededSampling(list(range(begin,begin+len(batch))),sampling)]))
                replies.extend(generated[:,width:].tolist())
            return replies
        cleanup=lambda:None
    else:
        from minisgl.core import SamplingParams
        from minisgl.llm import LLM
        llm=LLM(str(args.checkpoint),dtype=getattr(torch,args.dtype),cache_type='naive',memory_ratio=.65,
            max_running_req=args.max_running,cuda_graph_max_bs=args.max_running,max_seq_len_override=65536)
        replay=llm.engine.graph_runner.replay
        def observe_replay(batch):
            graph_calls[0]+=1;decode_sizes.add(batch.size)
            return replay(batch)
        llm.engine.graph_runner.replay=observe_replay
        if args.require_finite_logits:
            original_sample = llm.engine.sampler.sample
            def checked_sample(logits, arguments):
                assert torch.isfinite(logits).all(), 'Nonfinite FP16 generation logits'
                finite_checks[0] += logits.shape[0]
                return original_sample(logits, arguments)
            llm.engine.sampler.sample = checked_sample
        def generate(data,budget):
            sp=[SamplingParams(**sampling,max_tokens=budget,ignore_eos=True,seed=i) for i in range(len(data))]
            return [row['token_ids'] for row in llm.generate(data,sp)]
        cleanup=llm.shutdown
    try:
        torch.cuda.synchronize();loading_seconds=time.monotonic()-loading_started
        generate(prompts[:min(4,len(prompts))],16)
        torch.cuda.synchronize();graph_calls[0]=0;decode_sizes.clear();finite_checks[0]=0
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        replies=generate(prompts,args.tokens)
        torch.cuda.synchronize();seconds=time.monotonic()-started
        assert len(replies)==args.requests and all(len(row)==args.tokens for row in replies), dict(requested=args.tokens,actual_lengths=[len(row) for row in replies])
        result=dict(backend=args.backend,fused_operators=bool(getattr(llm.engine.model,'_use_fused_ops',False)) if args.backend=='minisgl' else None,serving_dtype=args.dtype,torch_version=torch.__version__,checkpoint=str(args.checkpoint),gpu=torch.cuda.get_device_name(),
            requests=args.requests,prompt_tokens=sum(map(len,prompts)),output_tokens=sum(map(len,replies)),
            prompt_sha256=hashlib.sha256(json.dumps(prompts,separators=(',',':')).encode()).hexdigest(),
            output_sha256=hashlib.sha256(json.dumps(replies,separators=(',',':')).encode()).hexdigest(),
            sampling=sampling,ignore_eos=True,seed_rule='request index',fixed_output_budget=args.tokens,
            hf_microbatch=args.batch_size if args.backend=='hf' else None,
            minisgl_max_running=args.max_running if args.backend=='minisgl' else None,
            seconds=seconds,output_tokens_per_second=sum(map(len,replies))/seconds,
            loading_and_graph_capture_seconds=loading_seconds,warmup_tokens=16,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            cuda_graph_decode_calls=graph_calls[0],actual_decode_batch_sizes=sorted(decode_sizes),
            finite_logits_required=args.require_finite_logits,finite_logit_rows_checked=finite_checks[0],
            validation_only_not_benchmark_score=True,finished_at=datetime.now(timezone.utc).isoformat())
        if args.backend=='minisgl' and args.max_running==4:
            # Requests with shorter budgets must release slots while older long
            # requests continue. New requests then join without a batch barrier.
            budgets=[64,1,128,2,192,3,32,16]
            seen=set();finished=set();admitted_while_older_active=[]
            original_forward=llm.engine.forward_batch;original_send=llm.offline_send_result
            def forward(batch,arguments):
                for req in batch.reqs:
                    if req.uid not in seen:
                        if any(uid<req.uid and uid not in finished for uid in seen):
                            admitted_while_older_active.append(req.uid)
                        seen.add(req.uid)
                return original_forward(batch,arguments)
            def send(messages):
                for msg in messages:
                    if msg.finished:finished.add(msg.uid)
                return original_send(messages)
            llm.engine.forward_batch=forward;llm.offline_send_result=send
            try:
                actual=llm.generate(prompts[:8],[SamplingParams(**sampling,max_tokens=b,ignore_eos=True,seed=i)
                    for i,b in enumerate(budgets)])
            finally:
                llm.engine.forward_batch=original_forward;llm.offline_send_result=original_send
            assert [len(row['token_ids']) for row in actual]==budgets
            assert any(uid>=4 for uid in admitted_while_older_active)
            result['continuous_batching_check']=dict(passed=True,requested_lengths=budgets,
                actual_lengths=[len(row['token_ids']) for row in actual],
                newly_admitted_while_older_requests_active=admitted_while_older_active)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as h:json.dump(result,h,indent=2);h.write('\n')
        print(json.dumps(result),flush=True)
    finally:cleanup()


if __name__=='__main__':main()
