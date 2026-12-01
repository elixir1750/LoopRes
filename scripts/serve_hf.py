"""Native HF service for the unchanged scripts.eval protocol and chat completions.

One process owns one GPU. Requests are micro-batched; each request retains its
own torch.Generator, so queue order and other requests never change its RNG.
Sampling follows configs/eval.yaml; grading remains entirely in scripts.eval.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future
import copy
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
import uuid

import torch
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
from transformers.generation.logits_process import (
    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)
import yaml

from loopres.data import chat_prompt, load_tokenizer


class SeededSampling(LogitsProcessor):
    """The HF temperature/top-k/top-p transform, with independent row RNGs.

    Returning one finite logit lets native generate handle KV caches, masks,
    EOS and padding. Its final argmax selects our sampled token. No global RNG
    is read or changed, including by concurrent evaluator threads.
    """
    def __init__(self, seeds, sampling):
        self.seeds = seeds
        self.sampling = sampling
        self.generators = None

    def __call__(self, input_ids, scores):
        if self.generators is None:
            self.generators = [torch.Generator(device=scores.device).manual_seed(seed) for seed in self.seeds]
        if scores.shape[0] != len(self.generators):
            raise ValueError('Seeded sampling requires one beam per request')
        if self.sampling['temperature'] <= 0:
            chosen = scores.argmax(-1, keepdim=True)
        else:
            scores = TemperatureLogitsWarper(self.sampling['temperature'])(input_ids, scores)
            scores = TopKLogitsWarper(self.sampling['top_k'])(input_ids, scores)
            scores = TopPLogitsWarper(self.sampling['top_p'])(input_ids, scores)
            probabilities = scores.softmax(-1)
            chosen = torch.stack([torch.multinomial(row, 1, generator=generator)
                for row, generator in zip(probabilities, self.generators)])
        return torch.full_like(scores, -torch.inf).scatter_(1, chosen, 0.)


class HFEngine:
    def __init__(self, model, tokenizer, evaluation):
        self.model, self.tokenizer, self.evaluation = model, tokenizer, evaluation
        vocabulary = tokenizer.get_vocab()
        self.stops = {tokenizer.eos_token_id, *(vocabulary[token] for token in
                      ('<|im_end|>', '<|endoftext|>') if token in vocabulary)} - {None}
        if not self.stops:
            raise ValueError('Tokenizer must define at least one stop token')
        self.pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else min(self.stops)

    @torch.inference_mode()
    def generate(self, prompts, seeds):
        device = next(self.model.parameters()).device
        width = max(map(len, prompts))
        ids = torch.full((len(prompts), width), self.pad, device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, prompt in enumerate(prompts):
            ids[index, -len(prompt):] = torch.tensor(prompt, device=device)
            mask[index, -len(prompt):] = 1
        settings = copy.deepcopy(self.model.generation_config)
        settings.do_sample, settings.num_beams = False, 1
        settings.temperature, settings.top_p, settings.top_k = 1., 1., 0
        settings.repetition_penalty, settings.no_repeat_ngram_size = 1., 0
        settings.eos_token_id, settings.pad_token_id = sorted(self.stops), self.pad
        settings.max_new_tokens = self.evaluation['max_new_tokens']
        settings.use_cache = True
        processor = SeededSampling(seeds, self.evaluation['sampling'])
        generated = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=settings,
                                        logits_processor=LogitsProcessorList([processor]))[:, width:]
        replies = []
        for row in generated.tolist():
            stop = next((index for index, token in enumerate(row) if token in self.stops), len(row))
            replies.append(row[:stop])
        return replies


@dataclass
class Pending:
    prompt: list[int]
    seed: int
    future: Future


class Batcher:
    def __init__(self, engine, size=4, wait_ms=20, status=None):
        self.engine, self.size, self.wait_ms, self.status = engine, size, wait_ms, status
        self.queue = queue.Queue(maxsize=1024)
        self.completed, self.tokens, self.batches = 0, 0, 0
        threading.Thread(target=self.run, daemon=True, name='hf-generation').start()

    def submit(self, prompt, seed):
        if not isinstance(prompt, list) or not prompt or any(type(token) is not int or
                not 0 <= token < self.engine.model.config.vocab_size for token in prompt):
            raise ValueError('input_ids must be a nonempty list of valid token IDs')
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError('seed must be an integer in [0,2**63)')
        future = Future()
        self.queue.put(Pending(prompt, seed, future), timeout=10)
        return future.result()

    def run(self):
        while True:
            batch = [self.queue.get()]
            deadline = time.monotonic() + self.wait_ms / 1000
            while len(batch) < self.size:
                try:
                    batch.append(self.queue.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            started = time.monotonic()
            try:
                replies = self.engine.generate([r.prompt for r in batch], [r.seed for r in batch])
                self.completed += len(batch)
                self.tokens += sum(map(len, replies))
                self.batches += 1
                for request, reply in zip(batch, replies):
                    request.future.set_result(reply)
                record = dict(completed_requests=self.completed, output_tokens=self.tokens, batches=self.batches,
                    batch_size=len(batch), batch_seconds=time.monotonic() - started,
                    queued=self.queue.qsize(), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30
                    if torch.cuda.is_available() else 0)
                if self.status:
                    temporary = self.status.with_suffix('.tmp')
                    temporary.write_text(json.dumps(record, indent=2) + '\n')
                    temporary.replace(self.status)
                print(json.dumps(record), flush=True)
            except Exception as error:
                for request in batch:
                    if not request.future.done():
                        request.future.set_exception(error)


def handler(batcher, checkpoint):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def respond(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/v1/models':
                self.respond(200, dict(object='list', data=[dict(id=str(checkpoint), root=str(checkpoint), object='model')]))
            else:
                self.respond(404, dict(error='Unknown endpoint'))

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                body = json.loads(self.rfile.read(length))
                if self.path == '/generate_ids':
                    tokens = batcher.submit(body['input_ids'], body['seed'])
                    self.respond(200, dict(token_ids=tokens))
                elif self.path == '/v1/chat/completions':
                    if body.get('stream'):
                        raise ValueError('Streaming is unsupported')
                    fixed = batcher.engine.evaluation
                    for key, value in fixed['sampling'].items():
                        if key in body and body[key] != value:
                            raise ValueError(f'{key} is fixed by the evaluation config')
                    for key in ('max_tokens', 'max_completion_tokens'):
                        if key in body and body[key] != fixed['max_new_tokens']:
                            raise ValueError('The token limit is fixed by the evaluation config')
                    if body.get('n', 1) != 1:
                        raise ValueError('n must be 1; use independent seeded requests')
                    tokenizer = batcher.engine.tokenizer
                    text = chat_prompt(tokenizer, body['messages'])
                    prompt = tokenizer(text, add_special_tokens=False).input_ids
                    tokens = batcher.submit(prompt, body.get('seed', 0))
                    self.respond(200, dict(id='chatcmpl-' + uuid.uuid4().hex, object='chat.completion',
                        created=int(time.time()), model=str(checkpoint), choices=[dict(index=0,
                        message=dict(role='assistant', content=tokenizer.decode(tokens, skip_special_tokens=True)),
                        finish_reason='length' if len(tokens) == fixed['max_new_tokens'] else 'stop')],
                        usage=dict(prompt_tokens=len(prompt), completion_tokens=len(tokens),
                                   total_tokens=len(prompt) + len(tokens))))
                else:
                    self.respond(404, dict(error='Unknown endpoint'))
            except (ValueError, KeyError, TypeError) as error:
                self.respond(400, dict(error=dict(type=type(error).__name__, message=str(error))))
            except Exception as error:
                self.respond(500, dict(error=dict(type=type(error).__name__)))

        def log_message(self, *_):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--evaluation-config', type=Path, default=Path('configs/eval.yaml'))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=30080)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--status', type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    evaluation = yaml.safe_load(args.evaluation_config.read_text())
    checkpoint = args.checkpoint.resolve()
    tokenizer = load_tokenizer(str(checkpoint))
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2').cuda().eval()
    batcher = Batcher(HFEngine(model, tokenizer, evaluation), args.batch_size, status=args.status)
    server = ThreadingHTTPServer((args.host, args.port), handler(batcher, checkpoint))
    print(json.dumps(dict(ready=True, checkpoint=str(checkpoint), evaluation=evaluation,
                         batch_size=args.batch_size, endpoint=f'http://{args.host}:{args.port}')), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
