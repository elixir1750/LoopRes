"""Independent HF/minisgl prefill and forced cached-decode numerical checks.

Run reference in the pinned HF environment and compare in the minisgl environment,
on compute. These checks are implementation validation, not benchmark scores.
"""
import argparse
import copy
import json
from pathlib import Path

import torch


def native_cached_top(model, prompts, forced, pad_token_id):
    """Capture raw native-generate logits before forcing identical suffixes."""
    from transformers import LogitsProcessor, LogitsProcessorList

    device = next(model.parameters()).device
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad_token_id, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for index, prompt in enumerate(prompts):
        ids[index, -len(prompt):] = torch.tensor(prompt, device=device)
        mask[index, -len(prompt):] = 1
    expected = torch.tensor(forced, device=device, dtype=torch.long)

    class Force(LogitsProcessor):
        index = 0

        def __call__(self, input_ids, scores):
            chosen = expected[:, self.index:self.index + 1]
            self.index += 1
            return torch.full_like(scores, -torch.inf).scatter_(1, chosen, 0.)

    settings = copy.deepcopy(model.generation_config)
    settings.do_sample, settings.num_beams = False, 1
    settings.temperature, settings.top_p, settings.top_k = 1., 1., 0
    settings.eos_token_id, settings.pad_token_id = None, pad_token_id
    settings.repetition_penalty, settings.no_repeat_ngram_size = 1., 0
    settings.max_new_tokens, settings.use_cache = 16, True
    with torch.inference_mode():
        result = model.generate(input_ids=ids, attention_mask=mask, generation_config=settings,
            logits_processor=LogitsProcessorList([Force()]), return_dict_in_generate=True, output_logits=True)
    assert torch.equal(result.sequences[:, width:], expected) and len(result.logits) == 16
    logits = torch.stack(result.logits, dim=1).float()
    assert torch.isfinite(logits).all()
    top = logits.topk(20)
    return [dict(ids=ids.cpu(), values=values.cpu()) for ids, values in zip(top.indices, top.values)]


def reference(args):
    from transformers import PreTrainedTokenizerFast
    from loopres.baselines import RecurrentConfig, RecurrentForCausalLM, build_baseline
    from loopres.data import load_tokenizer

    torch.manual_seed(8128)
    tiny, baseline = args.case.split('-')
    tiny = tiny == 'toy'
    destination = args.output / args.case
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint = destination / 'checkpoint'
    if tiny:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        settings = RecurrentConfig(baseline=baseline, steps=3 if baseline == 'huginn' else 2,
            loop_layers=(1, 3) if baseline == 'huginn' else (0, 4),
            num_hidden_layers=4, hidden_size=128, intermediate_size=256,
            num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            vocab_size=256, max_position_embeddings=512, rope_theta=10000.,
            rms_norm_eps=1e-6, tie_word_embeddings=False, eos_token_id=2,
            bos_token_id=1, pad_token_id=3, attention_dropout=0.)
        settings._attn_implementation = 'flash_attention_2'
        model = RecurrentForCausalLM(settings).to(device='cuda', dtype=torch.bfloat16).eval()
        # Nonuniform trained-like parameters expose missed/extra loop norms and
        # omitted learned injection terms that identity-only checks can miss.
        with torch.no_grad():
            model.model.norm.weight.copy_(torch.linspace(.5, 1.5, 128, device='cuda'))
            if baseline == 'huginn':
                injection = model.model.injection
                injection.log_step.copy_(torch.linspace(-.6, .4, 128, device='cuda'))
                injection.log_rate.copy_(torch.linspace(-.8, .2, 128, device='cuda'))
                injection.input_projection.weight.add_(.04 * torch.randn_like(injection.input_projection.weight))
        vocabulary = {f'tok{i}': i for i in range(256)}
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token='tok0')),
            unk_token='tok0', bos_token='tok1', eos_token='tok2', pad_token='tok3')
    else:
        model = build_baseline(str(args.base), 'flash_attention_2', dict(baseline=baseline,
            steps=3 if baseline == 'huginn' else 2,
            loop_layers=(7, 21) if baseline == 'huginn' else (0, 28)), torch.bfloat16).cuda().eval()
        tokenizer = load_tokenizer(str(args.base))
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    saved = json.loads((checkpoint / 'config.json').read_text())
    assert saved['architectures'] == ['RecurrentForCausalLM']
    upper = min(model.config.vocab_size, 12000)
    prompts = [torch.randint(4, upper, (length,)).tolist() for length in (7, 23, 61)]
    forced = [torch.randint(4, upper, (16,)).tolist() for _ in prompts]
    sequences = [prompt + suffix for prompt, suffix in zip(prompts, forced)]
    top = []
    with torch.inference_mode():
        for sequence in sequences:
            logits = model(torch.tensor([sequence], device='cuda'), use_cache=False).logits[0].float()
            values, ids = logits.topk(20)
            top.append(dict(ids=ids.cpu(), values=values.cpu()))
    cached_top = native_cached_top(model, prompts, forced, tokenizer.pad_token_id)
    torch.save(dict(case=args.case, checkpoint=str(checkpoint), prompts=prompts, forced=forced,
                    sequences=sequences, top=top, cached_top=cached_top,
                    effective_layers=model.config.effective_layers),
               destination / 'reference.pt')
    print(json.dumps(dict(case=args.case, checkpoint=str(checkpoint), effective_layers=model.config.effective_layers,
                         trained_like_perturbations=tiny, reference='Independent HF full causal forward and native cached generate raw logits')), flush=True)


def compare(args):
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM
    from minisgl.models import ModelConfig
    from minisgl.utils import cached_load_hf_config

    destination = args.output / args.case
    ref = torch.load(destination / 'reference.pt', map_location='cpu', weights_only=False)
    config = ModelConfig.from_hf(cached_load_hf_config(ref['checkpoint']))
    assert config.num_layers == ref['effective_layers'] == (8 if args.case.startswith('toy-') else 56)
    assert config.loop['baseline'] == args.case.split('-')[1]
    limits = dict(mean=.004, maximum=.025, margin=.025) if args.case.startswith('toy-') else dict(mean=.08, maximum=.5, margin=.25)
    metrics = {'prefill': [], 'cached_decode': [], 'cached_decode_native': []}
    cached_prompt_means = {}

    def check(logits, ids, values, mode, request):
        logits = logits.float().cpu()
        delta = (logits.gather(-1, ids) - values).abs()
        selected = logits.argmax(-1)
        same = selected == ids[:, 0]
        margin = 0.
        for row in (~same).nonzero().flatten().tolist():
            matches = (ids[row] == selected[row]).nonzero().flatten()
            assert len(matches), 'Minisgl top token is outside the independent HF top20'
            gap = float(values[row, 0] - values[row, matches[0]])
            assert gap <= limits['margin'], (args.case, mode, 'top-token disagreement exceeds BF16 tolerance', gap)
            margin = max(margin, gap)
        maximum, mean = float(delta.max()), float(delta.mean())
        # The mean criterion is over a complete prompt's positions, just as in
        # prefill and the original parity test. Decode callbacks contain only one
        # position, so defer their mean until all 16 forced positions are present.
        # The pointwise maximum and top-token near-tie guards remain unchanged.
        assert torch.isfinite(delta).all() and maximum <= limits['maximum'], (args.case, mode, maximum, mean)
        if mode == 'prefill':
            assert mean <= limits['mean'], (args.case, mode, request, mean)
        metrics[mode].append(dict(request=request, positions=len(logits), top_token_matches=int(same.sum()),
                                  mean_top20_difference=mean, max_top20_difference=maximum,
                                  largest_disagreement_reference_margin=margin))

    llm = LLM(ref['checkpoint'], cache_type='naive', memory_ratio=.25, cuda_graph_max_bs=4,
              max_seq_len_override=65536)
    try:
        for request, (logits, top) in enumerate(zip(llm.score(ref['sequences']), ref['top'])):
            check(logits, top['ids'], top['values'], 'prefill', request)
        # Force the same independent suffixes through real paged KV caches and
        # CUDA graph decode, avoiding divergent sampled prefixes in the comparison.
        active = [None]
        graph_calls = [0]
        original_forward = llm.engine.forward_batch
        original_sample = llm.engine.sampler.sample
        original_replay = llm.engine.graph_runner.replay
        seen = set()

        def replay(batch):
            graph_calls[0] += 1
            return original_replay(batch)

        def forward(batch, arguments):
            active[0] = batch
            try:
                return original_forward(batch, arguments)
            finally:
                active[0] = None

        def sample(logits, arguments):
            batch = active[0]
            assert batch is not None
            tokens = []
            for row, request in enumerate(batch.reqs):
                position = request.cached_len - request.prompt_len
                assert 0 <= position < 16
                key = (request.uid, position)
                assert key not in seen
                seen.add(key)
                offset = len(ref['prompts'][request.uid]) - 1 + position
                top = ref['top'][request.uid]
                check(logits[row:row + 1], top['ids'][offset:offset + 1],
                      top['values'][offset:offset + 1], 'cached_decode', request.uid)
                cached_top = ref['cached_top'][request.uid]
                check(logits[row:row + 1], cached_top['ids'][position:position + 1],
                      cached_top['values'][position:position + 1], 'cached_decode_native', request.uid)
                tokens.append(ref['forced'][request.uid][position])
            return torch.tensor(tokens, device=logits.device, dtype=torch.int64)

        llm.engine.forward_batch = forward
        llm.engine.sampler.sample = sample
        llm.engine.graph_runner.replay = replay
        try:
            replies = llm.generate(ref['prompts'], SamplingParams(max_tokens=16, ignore_eos=True))
        finally:
            llm.engine.forward_batch = original_forward
            llm.engine.sampler.sample = original_sample
            llm.engine.graph_runner.replay = original_replay
        observed = [row['token_ids'] for row in replies]
        assert observed == ref['forced'], dict(expected_lengths=[16] * 3,
            actual_lengths=[len(row) for row in observed])
        assert len(seen) == 48
        for mode in ('cached_decode', 'cached_decode_native'):
            assert len(metrics[mode]) == 48
            cached_prompt_means[mode] = []
            for request in range(3):
                rows = [row for row in metrics[mode] if row['request'] == request]
                count = sum(row['positions'] for row in rows)
                assert count == 16
                mean = sum(row['mean_top20_difference'] * row['positions'] for row in rows) / count
                assert mean <= limits['mean'], (args.case, mode, request, mean)
                cached_prompt_means[mode].append(dict(request=request, positions=count, mean=mean))
        assert graph_calls[0] >= 1, 'Must exercise actual CUDA graph cached decode'
        budgets = []
        if args.case == 'toy-huginn':
            # Exercise the actual overlapping scheduler, with non-EOS continuations,
            # through the full production output budget. Counting arguments alone
            # does not catch a GPU lookahead that drops the final in-flight token.
            def constant_token(logits, arguments):
                return torch.full((logits.shape[0],), 4, dtype=torch.int64, device=logits.device)

            llm.engine.sampler.sample = constant_token
            try:
                for budget in (1, 2, 3, 16, 32768):
                    row = llm.generate([ref['prompts'][0]],
                        SamplingParams(max_tokens=budget, ignore_eos=True))[0]['token_ids']
                    assert len(row) == budget and all(token == 4 for token in row), (budget, len(row))
                    budgets.append(dict(requested=budget, returned=len(row), ignore_eos=True))
            finally:
                llm.engine.sampler.sample = original_sample
        summary = dict(case=args.case, passed=True, effective_cache_layers=config.num_layers,
            limits=limits, metrics=metrics, independent_hf_full_forward_reference=True,
            independent_hf_native_cached_reference=True, cached_prompt_means=cached_prompt_means,
            mean_aggregation='all positions per prompt, for both prefill and cached decode',
            pointwise_maximum_and_disagreement_margin_unchanged=True,
            forced_cached_positions=48, cuda_graph_replay_calls=graph_calls[0],
            actual_output_length_checks=budgets,
            validation_only_not_benchmark=True)
        (destination / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps({key: value for key, value in summary.items() if key != 'metrics'}), flush=True)
    finally:
        llm.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['reference', 'compare'])
    parser.add_argument('--case', choices=['toy-huginn', 'toy-ouro', 'real-huginn', 'real-ouro'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base', type=Path)
    args = parser.parse_args()
    {'reference': reference, 'compare': compare}[args.operation](args)


if __name__ == '__main__':
    main()
