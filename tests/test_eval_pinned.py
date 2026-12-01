import json
from pathlib import Path
import tempfile
import unittest

from scripts.eval import run
from scripts.eval_pinned import guard_generation_budget, prepare_tasks
from tests.test_eval import tiny_tokenizer


class PinnedEvaluationTests(unittest.TestCase):
    def test_generation_context_cannot_reduce_requested_output_budget(self):
        class RecordingClient:
            def __init__(self):
                self.received = []

            def generate(self, prompts):
                self.received.extend(prompts)
                return [[7] for _ in prompts]

        client = RecordingClient()
        observed = guard_generation_budget(client, max_new_tokens=6, context_capacity=8)
        self.assertEqual(client.generate([[1, 2]]), [[7]])
        with self.assertRaisesRegex(ValueError, 'full output budget'):
            client.generate([[1, 2, 3]])
        self.assertEqual(client.received, [[1, 2]])
        self.assertEqual(observed['max_prompt_tokens'], 2)

    def test_local_rows_keep_original_judge_and_sample_averaging(self):
        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(['\\boxed{2}'])
        tokenizer.chat_template = '{% for m in messages %}{{ m["content"] }}{% endfor %}'
        answer = tokenizer.convert_tokens_to_ids('\\boxed{2}')

        class FixedReplies:
            urls = ['inprocess-protocol-check']
            def generate(self, prompts):
                return [[answer] for _ in prompts]

        server = FixedReplies()
        server.tokenizer = tokenizer
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'MATH-500.jsonl').write_text('\n'.join(json.dumps(dict(problem=f'Example {n}', answer=str(n)))
                                                       for n in (2, 3)) + '\n')
            tasks = root / 'tasks'
            source = Path(__file__).resolve().parents[1] / 'scripts/tasks'
            records = prepare_tasks(source, root, ['math500'], tasks)
            self.assertEqual(records['math500']['rows'], 2)
            self.assertEqual((tasks / 'utils.py').read_bytes(), (source / 'utils.py').read_bytes())
            evaluation = dict(sampling=dict(temperature=.6, top_p=.95, top_k=20), max_new_tokens=32768,
                              benchmarks=dict(math500=dict(task='loopres_math500', samples=2)))
            scores = run(server, evaluation, ['math500'], root / 'scores', seed=0, tasks_path=tasks)
            self.assertEqual(scores['math500']['documents'], 2)
            self.assertEqual(scores['math500']['math_verify,none'], .5)


if __name__ == '__main__':
    unittest.main()


def test_minisgl_server_command_preserves_budget_and_explicit_precision(tmp_path):
    from scripts.eval_pinned import server_command
    import json
    evaluation = dict(sampling=dict(temperature=.6, top_p=.95, top_k=20), max_new_tokens=32768)
    command = server_command(tmp_path/'checkpoint', 'minisgl', 'mini-python', 30080,
        evaluation, tmp_path/'eval.yaml', server_dtype='float16')
    assert command[:3] == ['mini-python', '-m', 'minisgl']
    assert command[command.index('--dtype')+1] == 'float16'
    assert command[command.index('--max-seq-len-override')+1] == '65536'
    assert json.loads(command[command.index('--sampling')+1]) == evaluation['sampling'] | dict(max_tokens=32768)
    assert '--repeat-check' not in command


def test_hf_server_command_keeps_native_interface(tmp_path):
    from scripts.eval_pinned import server_command
    evaluation = dict(sampling=dict(temperature=.6, top_p=.95, top_k=20), max_new_tokens=32768)
    command = server_command(tmp_path/'checkpoint', 'hf', 'native-python', 30080,
        evaluation, tmp_path/'eval.yaml', batch_size=4, status=tmp_path/'status.json')
    assert command[:3] == ['native-python', '-m', 'scripts.serve_hf']
    assert '--checkpoint' in command and '--model-path' not in command
    assert command[command.index('--batch-size')+1] == '4'
    assert '--dtype' not in command
    import pytest
    with pytest.raises(ValueError, match='explicit server dtype'):
        server_command(tmp_path/'checkpoint', 'hf', 'native-python', 30080,
            evaluation, tmp_path/'eval.yaml', server_dtype='float16')


def test_recurrent_precision_default_is_specific_to_saved_baselines(tmp_path):
    import json
    from scripts.eval_pinned import server_command
    from scripts.serve import recurrent_serving_dtype
    evaluation = dict(sampling=dict(temperature=.6, top_p=.95, top_k=20), max_new_tokens=32768)
    for baseline in ('huginn', 'ouro'):
        (tmp_path/'config.json').write_text(json.dumps(dict(model_type='loopres_baseline', baseline=baseline)))
        assert recurrent_serving_dtype(tmp_path) == 'float16'
        assert recurrent_serving_dtype(tmp_path, 'bfloat16') == 'bfloat16'
        command = server_command(tmp_path, 'minisgl', 'mini-python', 30080, evaluation, tmp_path/'eval.yaml')
        assert command[command.index('--dtype')+1] == 'float16'
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='loopres')))
    assert recurrent_serving_dtype(tmp_path) is None
    command = server_command(tmp_path, 'minisgl', 'mini-python', 30080, evaluation, tmp_path/'eval.yaml')
    assert '--dtype' not in command
