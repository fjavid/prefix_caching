import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from inference_benchmark.benchmark_config import (
    BackendConfig, BenchmarkConfig, DatasetConfig, LayoutTask, OutputConfig,
)
from inference_benchmark.run_metadata import capture_run_metadata


REPO = Path(__file__).resolve().parents[1]


class RunMetadataTests(unittest.TestCase):
    def setUp(self):
        (REPO / 'tmp').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=REPO / 'tmp', prefix='run-metadata-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_manifest_tracks_content_and_reports_unknown_revision(self):
        data = self.root / 'layout.jsonl'
        data.write_text('first input')
        source = self.root / 'untracked.py'
        source.write_text('value = 1\n')
        model = self.root / 'model'
        model.mkdir()
        (model / 'config.json').write_text('{}')
        config = BenchmarkConfig(BackendConfig(model_name=str(model)),
                                 DatasetConfig([LayoutTask('original', str(data))], order_seed=3),
                                 OutputConfig(str(self.root)))

        def command(args, cwd=None):
            if args[:2] == ['git', 'ls-files']:
                return 'untracked.py\0'
            if args[:2] == ['git', 'rev-parse']:
                return 'test-revision'
            if args[:2] == ['git', 'status']:
                return '?? untracked.py'
            return None

        with patch('inference_benchmark.run_metadata._command', side_effect=command):
            first = capture_run_metadata(config, self.root)
            self.assertIsNone(first['model']['recorded_hf_revision'])
            self.assertIsNone(first['gpu_inventory_csv'])
            self.assertTrue(first['git_dirty'])
            self.assertEqual(first['input_sha256'][str(data)], hashlib.sha256(b'first input').hexdigest())
            data.write_text('second input')
            source.write_text('value = 2\n')
            download = model / '.cache/huggingface/download'
            download.mkdir(parents=True)
            (download / 'config.json.metadata').write_text('hf-commit\netag\n0\n')
            second = capture_run_metadata(config, self.root)
        self.assertNotEqual(first['input_sha256'], second['input_sha256'])
        self.assertNotEqual(first['source_sha256'], second['source_sha256'])
        self.assertEqual(second['model']['recorded_hf_revision'], 'hf-commit')
        json.dumps(second)  # Manifest is directly serializable into the summary.

    def test_pipeline_repeat_paths_exports_and_benchmark_flags_without_jobs(self):
        binaries = self.root / 'bin'
        binaries.mkdir()
        submission_log = self.root / 'submissions'
        python_log = self.root / 'python-arguments'
        for name, body in {
            'sbatch': 'printf "%s\\n" "$@" >> "$SUBMISSION_LOG"\nprintf "12345\\n"\n',
            'module': 'exit 0\n',
        }.items():
            script = binaries / name
            script.write_text('#!/bin/bash\n' + body)
            script.chmod(0o755)
        project = self.root / 'project'
        activate = project / '.venv/bin/activate'
        activate.parent.mkdir(parents=True)
        activate.write_text('python() { printf "%s\\n" "$@" >> "$PYTHON_LOG"; }\n')
        env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                   SUBMISSION_LOG=str(submission_log), PYTHON_LOG=str(python_log),
                   PROJECT_ROOT=str(project), SCRATCH_ROOT=str(self.root / 'scratch'),
                   SCRATCH=str(self.root), MODEL_TAG='Llama-3.1-8B-Instruct',
                   RUN_ID='repeat_01', ORDER_SEED='7', CACHE_MODES='on off',
                   STRATEGIES='original stable_first', MUTATION_TYPES='typo',
                   MUTATION_TYPE='typo', SKIP_MUTATION='1', SKIP_LAYOUTS='1',
                   SKIP_BENCHMARK='0', SKIP_ANALYSIS='0', PIPELINE_DIR=str(REPO),
                   MAX_CASES='50', STRATEGY='', CACHE_MODE='',
                   GPU_MEMORY_UTILIZATION='0.7', KV_CACHE_MEMORY_BYTES='2147483648')
        result = subprocess.run(['bash', str(REPO / 'run_pipeline.sh')], env=env,
                                check=True, text=True, capture_output=True)
        self.assertIn('benchmark_results/repeat_01/', result.stdout)
        self.assertIn('analysis/repeat_01/', result.stdout)
        self.assertIn('RUN_ID=repeat_01', submission_log.read_text())
        self.assertIn('ORDER_SEED=7', submission_log.read_text())
        self.assertIn('CACHE_MODES=on off', submission_log.read_text())
        self.assertIn('GPU_MEMORY_UTILIZATION=0.7', submission_log.read_text())
        self.assertIn('KV_CACHE_MEMORY_BYTES=2147483648', submission_log.read_text())
        logs = self.root / 'scratch/Llama-3.1-8B-Instruct/logs/repeat_01'
        self.assertTrue(logs.is_dir())
        self.assertIn(f'--output={logs}/%x-%j.out', submission_log.read_text())
        self.assertIn(f'--error={logs}/%x-%j.err', submission_log.read_text())
        self.assertIn('--account=def-mmehride', submission_log.read_text())
        model_root = self.root / 'scratch/Llama-3.1-8B-Instruct'
        layouts = model_root / 'prompt_organization'
        layouts.mkdir(parents=True)
        for name in ('original', 'stable_first'):
            (layouts / f'rag_typo_{name}.jsonl').touch()
        subprocess.run(['bash', str(REPO / 'submit_interface_benchmark.sh')],
                       env=dict(env, SLURM_JOB_ID='12345'),
                       check=True, text=True, capture_output=True)
        arguments = python_log.read_text()
        self.assertEqual(arguments.count('--order-seed\n7\n'), 2)
        self.assertEqual(arguments.count('--gpu-memory-utilization\n0.7\n'), 2)
        self.assertEqual(arguments.count('--kv-cache-memory-bytes\n2147483648\n'), 2)
        self.assertIn(str(model_root / 'benchmark_results/repeat_01'), arguments)
        self.assertLess(arguments.index('--enable-prefix-caching'),
                        arguments.index('--disable-prefix-caching'))
        self.assertIn(str(layouts / 'rag_typo_original.jsonl'), arguments)

        # Population mode uses the same launcher/Slurm chain, with analysis in
        # the GPU job and no separate pairwise analyzer. An external venv is valid.
        submission_log.write_text('')
        external_venv = self.root / 'venvs/population'
        (external_venv / 'bin').mkdir(parents=True)
        (external_venv / 'bin/activate').write_text(activate.read_text())
        env.update(BENCHMARK_PROTOCOL='populate_then_query', VENV_DIR=str(external_venv),
                   POPULATION_MAX_RECORDS='4', POPULATION_KV_BUDGETS='2147483648',
                   POPULATION_MAX_NEW_TOKENS='32', POPULATION_BATCH_ALL='1',
                   SKIP_MUTATION='0', SKIP_LAYOUTS='0')
        population = subprocess.run(['bash', str(REPO / 'run_pipeline.sh')], env=env,
                                    check=True, text=True, capture_output=True)
        submissions = submission_log.read_text()
        for name in ('submit_build_mutation.sh', 'submit_apply_layouts.sh', 'submit_cache_population.sh'):
            self.assertIn(name, submissions)
        self.assertNotIn('submit_interface_benchmark.sh', submissions)
        self.assertNotIn('submit_analysis.sh', submissions)
        self.assertEqual(submissions.count('--dependency=afterok:12345'), 2)
        self.assertIn(f'VENV_DIR={external_venv}', submissions)
        self.assertIn('BENCHMARK_PROTOCOL=populate_then_query', submissions)
        self.assertIn('POPULATION_KV_BUDGETS=2147483648', submissions)
        self.assertIn('POPULATION_MAX_RECORDS=4', submissions)
        self.assertIn('POPULATION_MAX_NEW_TOKENS=32', submissions)
        self.assertIn('POPULATION_BATCH_ALL=1', submissions)
        self.assertIn('SKIP_ANALYSIS=0', submissions)
        self.assertIn('benchmark_results/repeat_01/population/rag_typo/', population.stdout)

        # Missing environment must stop on the login node before any submission.
        submission_log.write_text('')
        env['VENV_DIR'] = str(self.root / 'missing_environment')
        missing = subprocess.run(['bash', str(REPO / 'run_pipeline.sh')], env=env,
                                 text=True, capture_output=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('environment missing', missing.stderr)
        self.assertEqual(submission_log.read_text(), '')

    def test_gpu_workers_refuse_execution_outside_slurm(self):
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        for name in ('submit_interface_benchmark.sh', 'submit_cache_population.sh'):
            run = subprocess.run(['bash', str(REPO / name)], env=env, text=True, capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('Slurm worker', run.stderr)

    def test_login_preparation_creates_and_reuses_selected_environment(self):
        binaries = self.root / 'bin'
        binaries.mkdir()
        project = self.root / 'project'
        project.mkdir()
        environment = self.root / 'shared_environment'
        calls = self.root / 'calls'
        python_log = self.root / 'python_calls'
        activation = self.root / 'activation_template'
        activation.write_text(
            'python() { printf "%s\\n" "$VENV_DIR" "$@" >> "$PYTHON_LOG"; }\n'
            'deactivate() { :; }\n'
        )
        # All package/download commands are stubs; no installation or network.
        commands = {
            'module': 'exit 0\n',
            'avail_wheels': 'exit 0\n',
            'pip': 'printf "pip %s\\n" "$*" >> "$CALL_LOG"\n',
            'virtualenv': ('printf "virtualenv %s\\n" "$*" >> "$CALL_LOG"\n'
                           'mkdir -p "$2/bin"\ncp "$ACTIVATION_TEMPLATE" "$2/bin/activate"\n'),
            'hf': ('printf "hf %s\\n" "$*" >> "$CALL_LOG"\n'
                   'while [[ "$1" != --local-dir ]]; do shift; done\n'
                   'mkdir -p "$2"\nprintf "{}\\n" > "$2/config.json"\n'),
        }
        for name, body in commands.items():
            path = binaries / name
            path.write_text('#!/bin/bash\nset -eu\n' + body)
            path.chmod(0o755)
        env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
                   PROJECT_ROOT=str(project), VENV_DIR=str(environment),
                   SCRATCH=str(self.root / 'scratch'), SCRATCH_ROOT=str(self.root / 'scratch/runs'),
                   MODEL_TAG='TinyLlama-1.1B-Chat-v1.0', MODEL_PATH=str(project / 'models/tiny'),
                   MODEL_REPO='TinyLlama/TinyLlama-1.1B-Chat-v1.0', GATED='0',
                   CALL_LOG=str(calls), PYTHON_LOG=str(python_log),
                   ACTIVATION_TEMPLATE=str(activation), RUN_ID='')
        for _ in range(2):
            subprocess.run(['bash', str(REPO / 'prep_login.sh')], env=env,
                           check=True, text=True, capture_output=True)
        self.assertTrue((environment / 'bin/activate').is_file())
        self.assertFalse((project / '.venv').exists())
        self.assertEqual(calls.read_text().count('virtualenv --no-download'), 1)
        self.assertIn('pip install --no-index vllm==0.20.0', calls.read_text())
        self.assertEqual(python_log.read_text().count('prompt_mutation.prepare_rag_data'), 2)
        self.assertIn(str(self.root / 'scratch/runs/TinyLlama-1.1B-Chat-v1.0/processed/rag_examples.jsonl'),
                      python_log.read_text())


if __name__ == '__main__':
    unittest.main()
