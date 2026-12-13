import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from inference_benchmark.mixed_traffic_matrix import freeze_matrix, run_index
from test_mixed_analysis import provenance


REPO = Path(__file__).resolve().parents[1]


class MixedLauncherTests(unittest.TestCase):
    def test_full_matrix_maps_each_array_index_to_a_whole_unique_condition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'num_bases': 4000, 'max_model_len': 2048,
                                           'max_new_tokens': 64, 'requests_sha256': 'frozen',
                                           'pools': [{'pool_size': n} for n in (5000, 6000, 7000, 8000)]}))
            def load(path, size, layout, seed):
                return None, {'membership_sha256': str(size)}, {'trace_sha256': str((size, seed))}, None
            with patch('inference_benchmark.mixed_traffic_matrix.load_trace', side_effect=load), \
                 patch('inference_benchmark.mixed_traffic_matrix.capture_run_metadata', return_value=provenance()):
                path = freeze_matrix(manifest, root / 'run', root, order_seed=2)
                matrix = json.loads(path.read_text())
                self.assertEqual(len(matrix['conditions']), 96)
                self.assertEqual(matrix['max_parallel'], 8)
                self.assertTrue(all(c['concurrency'] == 16 for c in matrix['conditions'][:16]))
                keys = {(c['pool_size'], c['layout'], c['cache_mode'], c['concurrency']) for c in matrix['conditions']}
                self.assertEqual(len(keys), 96)
                with patch('inference_benchmark.mixed_traffic_matrix.run_mixed_condition') as run:
                    for i in range(96):
                        run_index(path, i)
                self.assertEqual(len({str(call.args[-1]) for call in run.call_args_list}), 96)
                for call, expected in zip(run.call_args_list, matrix['conditions']):
                    self.assertEqual(call.args[1], expected['pool_size'])
                    self.assertEqual(call.args[4], expected['concurrency'])
                    self.assertEqual(call.args[5].enable_prefix_caching, expected['cache_mode'] == 'on')
                    self.assertEqual(call.args[5].kv_cache_memory_bytes, 2147483648)
                    self.assertEqual(call.args[3], 2)

            binaries = root / 'bin'
            binaries.mkdir()
            log = root / 'sbatch.json'
            script = binaries / 'sbatch'
            script.write_text('#!/bin/bash\npython -c \'import json,os,sys; json.dump({"args":sys.argv[1:], "conditions":os.environ["MIXED_CONDITIONS"]}, open(os.environ["SBATCH_TEST_LOG"], "w"))\' "$@"\n')
            script.chmod(0o755)
            module = binaries / 'module'
            module.write_text('#!/bin/bash\nexit 0\n')
            module.chmod(0o755)
            venv = root / 'venv'
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin/activate').write_text(f'export PATH="{REPO}/.venv/bin:$PATH"\n')
            env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                       MIXED_CONDITIONS=str(path), PROJECT_ROOT=str(REPO), VENV_DIR=str(venv),
                       SCRATCH_ROOT=str(root / 'scratch'), MODEL_TAG='Llama-3.1-8B-Instruct',
                       MODEL_PATH=str(root), SBATCH_GRES='gpu:a100:1', SBATCH_TEST_LOG=str(log))
            subprocess.run(['bash', str(REPO / 'run_mixed_traffic.sh')], env=env, check=True, capture_output=True)
            submission = json.loads(log.read_text())
            self.assertIn('--array=0-95%8', submission['args'])
            self.assertIn('--gres=gpu:a100:1', submission['args'])
            self.assertIn('--ntasks=1', submission['args'])
            self.assertEqual(submission['conditions'], str(path.resolve()))
            subprocess.run(['bash', str(REPO / 'run_mixed_traffic.sh')], env=dict(env, MIXED_MAX_PARALLEL='6'), check=True, capture_output=True)
            self.assertIn('--array=0-95%6', json.loads(log.read_text())['args'])
            self.assertEqual(json.loads((path.parent / 'launch.json').read_text())['max_parallel'], 6)
            # Worker dispatches the frozen index, not shards or reconstructed parameters.
            arguments = root / 'worker-args'
            (venv / 'bin/activate').write_text(f'python() {{ printf "%s\\n" "$@" > "{arguments}"; }}\n')
            worker_env = dict(env, SLURM_JOB_ID='42', SLURM_ARRAY_TASK_ID='63', PIPELINE_DIR=str(REPO))
            subprocess.run(['bash', str(REPO / 'submit_mixed_traffic.sh')], env=worker_env, check=True)
            self.assertEqual(arguments.read_text().splitlines(),
                             ['-m', 'inference_benchmark.mixed_traffic_matrix', 'run', '--conditions', str(path), '--index', '63'])
            worker_env.update(MIXED_DIAGNOSTIC='1', MIXED_MANIFEST=str(manifest),
                              MIXED_DIAGNOSTIC_OUTPUT=str(root / 'diagnostic'))
            subprocess.run(['bash', str(REPO / 'submit_mixed_traffic.sh')], env=worker_env, check=True)
            self.assertIn('inference_benchmark.diagnose_mixed_pressure', arguments.read_text())

    def test_worker_refuses_login_node_inference(self):
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        result = subprocess.run(['bash', str(REPO / 'submit_mixed_traffic.sh')], env=env,
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('allocated Slurm job', result.stderr)


if __name__ == '__main__':
    unittest.main()
