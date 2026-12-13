import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from inference_benchmark.locality_matrix import freeze_matrix, run_index
from prompt_mutation.build_locality_pool import build_trace
from test_locality_pool import synthetic_families
from test_mixed_analysis import provenance


REPO = Path(__file__).resolve().parents[1]


def clean_environment():
    removed = {'BASH_ENV', 'PROJECT_ROOT', 'PIPELINE_DIR', 'VENV_DIR', 'MODEL_TAG',
               'MODEL_PATH', 'SCRATCH_ROOT', 'SBATCH_GRES', 'SBATCH_MEM', 'SBATCH_TIME',
               'SLURM_ACCOUNT', 'MIXED_CONDITIONS', 'MIXED_MAX_PARALLEL',
               'LOCALITY_CONDITIONS', 'LOCALITY_MAX_PARALLEL', 'SLURM_JOB_ID',
               'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'SLURM_ARRAY_TASK_ID'}
    return {key: value for key, value in os.environ.items()
            if key not in removed and not key.startswith('BASH_FUNC_')}


class LocalityLauncherTests(unittest.TestCase):
    def test_full_and_pilot_matrices_dispatch_unique_matched_conditions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            families, _ = synthetic_families(1024)
            manifest = {'num_bases': 1024, 'num_requests': 6144, 'total_requests': 1024,
                'max_model_len': 2048, 'max_new_tokens': 64, 'requests_sha256': 'frozen',
                'traces': [build_trace(families, cap, reuse) for cap in (8, 16, 32, 64)
                           for reuse in (20, 50, 80)]}
            manifest_path = root / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            with patch('inference_benchmark.locality_matrix.load_pool', return_value=(manifest, {})) as load, \
                 patch('inference_benchmark.locality_matrix.capture_run_metadata', return_value=provenance()):
                path = freeze_matrix(manifest_path, root / 'full', root)
                load.assert_called_once()
                matrix = json.loads(path.read_text())
                self.assertEqual(len(matrix['conditions']), 192)
                keys = {(c['kv_budget_gib'], c['concurrency'], c['reuse_percent'], c['layout'], c['cache_mode'])
                        for c in matrix['conditions']}
                self.assertEqual(len(keys), 192)
                for cap in (8, 16, 32, 64):
                    for reuse in (20, 50, 80):
                        matched = [c for c in matrix['conditions']
                                   if c['concurrency'] == cap and c['reuse_percent'] == reuse]
                        self.assertEqual(len({c['trace_sha256'] for c in matched}), 1)
                        self.assertTrue(all(c['total_requests'] == 1024 for c in matched))
                with patch('inference_benchmark.locality_matrix.run_locality_condition') as run:
                    for index in range(192):
                        run_index(path, index)
                self.assertEqual(len({str(call.args[-1]) for call in run.call_args_list}), 192)
                for call, expected in zip(run.call_args_list, matrix['conditions']):
                    self.assertEqual(call.args[1:5], (expected['layout'], 0, expected['concurrency'], expected['reuse_percent']))
                    config = call.args[5]
                    self.assertEqual(config.kv_cache_memory_bytes, expected['kv_budget_gib'] * 1024**3)
                    self.assertEqual(config.max_num_seqs, expected['concurrency'])
                    self.assertEqual(config.enable_prefix_caching, expected['cache_mode'] == 'on')
                pilot_path = freeze_matrix(manifest_path, root / 'pilot', root, pilot=True)
                pilot = json.loads(pilot_path.read_text())
                self.assertEqual(len(pilot['conditions']), 16)
                self.assertEqual({c['kv_budget_gib'] for c in pilot['conditions']}, {2, 16})
                self.assertEqual({c['concurrency'] for c in pilot['conditions']}, {8, 64})
                self.assertEqual({c['reuse_percent'] for c in pilot['conditions']}, {80})
                changed = provenance()
                changed['source_sha256'] = {'new': 'changed'}
                with patch('inference_benchmark.locality_matrix.capture_run_metadata', return_value=changed):
                    with self.assertRaisesRegex(ValueError, 'runtime changed'):
                        run_index(path, 0)

    def test_slurm_submission_resources_and_allocated_worker_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'conditions.json'
            path.write_text(json.dumps({'max_parallel': 8, 'conditions': [{}] * 192}))
            binaries = root / 'bin'
            binaries.mkdir()
            log = root / 'submission.json'
            python_link = binaries / 'python'
            python_link.symlink_to(sys.executable)
            sbatch = binaries / 'sbatch'
            sbatch.write_text('#!/bin/bash\npython -c \'import json,os,sys; json.dump({"args":sys.argv[1:], "conditions":os.environ["LOCALITY_CONDITIONS"], "model_tag":os.environ["MODEL_TAG"]}, open(os.environ["SBATCH_TEST_LOG"], "w"))\' "$@"\n')
            sbatch.chmod(0o755)
            module = binaries / 'module'
            module.write_text('#!/bin/bash\nexit 0\n')
            module.chmod(0o755)
            venv = root / 'venv'
            (venv / 'bin').mkdir(parents=True)
            (venv / 'bin/activate').write_text(':\n')
            env = dict(clean_environment(), PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                LOCALITY_CONDITIONS=str(path), PROJECT_ROOT=str(REPO), VENV_DIR=str(venv),
                SCRATCH_ROOT=str(root / 'scratch'), SBATCH_TEST_LOG=str(log))
            subprocess.run(['bash', str(REPO / 'run_locality.sh')], env=env, check=True, capture_output=True)
            submission = json.loads(log.read_text())
            self.assertIn('--array=0-191%8', submission['args'])
            self.assertIn('--gres=gpu:1', submission['args'])
            self.assertIn('--ntasks=1', submission['args'])
            self.assertIn('--time=00:30:00', submission['args'])
            self.assertEqual(submission['model_tag'], 'Llama-3.1-8B-Instruct')
            self.assertEqual(submission['conditions'], str(path.resolve()))
            subprocess.run(['bash', str(REPO / 'run_locality.sh')], env=dict(env, LOCALITY_MAX_PARALLEL='6'),
                           check=True, capture_output=True)
            self.assertIn('--array=0-191%6', json.loads(log.read_text())['args'])
            self.assertEqual(json.loads((root / 'launch.json').read_text())['max_parallel'], 6)
            for override in ({'LOCALITY_MAX_PARALLEL': '9'}, {'SBATCH_GRES': 'gpu:a100:2'}):
                result = subprocess.run(['bash', str(REPO / 'run_locality.sh')],
                                        env=dict(env, **override), capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            arguments = root / 'worker-args'
            (venv / 'bin/activate').write_text(
                f'python() {{ printf "%s\\n" "$@" > "{arguments}"; }}\n')
            worker_env = dict(env, SLURM_JOB_ID='42', SLURM_JOB_GPUS='0',
                              SLURM_ARRAY_TASK_ID='191', PIPELINE_DIR=str(REPO))
            subprocess.run(['bash', str(REPO / 'submit_locality.sh')], env=worker_env,
                           check=True, capture_output=True)
            self.assertEqual(arguments.read_text().splitlines(),
                ['-m', 'inference_benchmark.locality_matrix', 'run', '--conditions', str(path), '--index', '191'])
            for unallocated in (clean_environment(), dict(clean_environment(), SLURM_JOB_ID='cpu-job')):
                result = subprocess.run(['bash', str(REPO / 'submit_locality.sh')], env=unallocated,
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('allocated Slurm GPU job', result.stderr)


if __name__ == '__main__':
    unittest.main()
