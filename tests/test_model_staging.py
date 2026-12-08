import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]


class ModelStagingTests(unittest.TestCase):
    def setUp(self):
        (REPO / 'tmp').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=REPO / 'tmp', prefix='model-staging-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        project = self.root / 'project'
        self.model = project / 'models/llama'
        self.model.mkdir(parents=True)
        self.first_shard = self.model / 'model-00001-of-00002.safetensors'
        self.first_shard.write_bytes(b'completed shard')
        self.metadata = self.model / '.cache/huggingface/marker'
        self.metadata.parent.mkdir(parents=True)
        self.metadata.write_bytes(b'download metadata')
        self.index = {
            'weight_map': {'first': self.first_shard.name,
                           'second': 'model-00002-of-00002.safetensors'}
        }
        (self.model / 'model.safetensors.index.json').write_text(json.dumps(self.index))

        binaries = self.root / 'bin'
        binaries.mkdir()
        environment = self.root / 'environment'
        (environment / 'bin').mkdir(parents=True)
        (environment / 'bin/activate').write_text(
            'python() {\n'
            '  printf "%s\\n" "$*" >> "$PYTHON_LOG"\n'
            '  if [[ "$1" == - && "$#" == 2 ]]; then\n'
            '    "$STAGING_TEST_PYTHON" -B "$@"\n'
            '  fi\n'
            '}\n'
            'deactivate() { :; }\n'
        )
        # Execute the real completeness checker, with a local tokenizer stub.
        # All installation, download, and data-preparation commands are stubs.
        modules = self.root / 'modules'
        modules.mkdir()
        (modules / 'transformers.py').write_text(
            'from pathlib import Path\n'
            'class AutoTokenizer:\n'
            '    @staticmethod\n'
            '    def from_pretrained(path, *, local_files_only):\n'
            '        assert local_files_only\n'
            '        if not Path(path, "tokenizer.json").is_file():\n'
            '            raise OSError("tokenizer.json missing")\n'
        )
        commands = {
            'module': 'exit 0\n',
            'avail_wheels': 'exit 0\n',
            'pip': 'exit 0\n',
            'hf': (
                'printf "%s\\n" "$*" >> "$DOWNLOAD_LOG"\n'
                'if [[ "$STAGING_TEST_DOWNLOAD_FAIL" == 1 ]]; then\n'
                '  echo "Access denied (stub)" >&2\n'
                '  exit 17\n'
                'fi\n'
                '[[ "$1" == download && "$3" == --local-dir ]]\n'
                'printf "{}\\n" > "$4/config.json"\n'
                'if [[ "$STAGING_TEST_DOWNLOAD_INCOMPLETE" != 1 ]]; then\n'
                '  printf "remaining shard" > "$4/model-00002-of-00002.safetensors"\n'
                '  printf "{}\\n" > "$4/tokenizer.json"\n'
                'fi\n'
            ),
        }
        for name, body in commands.items():
            path = binaries / name
            path.write_text('#!/bin/bash\nset -eu\n' + body)
            path.chmod(0o755)
        self.download_log = self.root / 'downloads'
        self.python_log = self.root / 'python_calls'
        self.env = dict(
            os.environ, PATH=str(binaries) + os.pathsep + os.environ['PATH'],
            PROJECT_ROOT=str(project), VENV_DIR=str(environment),
            SCRATCH_ROOT=str(self.root / 'scratch'), RUN_ID='',
            MODEL_TAG='Llama-3.1-8B-Instruct', MODEL_PATH=str(self.model),
            MODEL_REPO='meta-llama/Llama-3.1-8B-Instruct', GATED='0',
            STAGING_TEST_PYTHON=sys.executable, PYTHONPATH=str(modules),
            STAGING_TEST_DOWNLOAD_FAIL='0', STAGING_TEST_DOWNLOAD_INCOMPLETE='0',
            DOWNLOAD_LOG=str(self.download_log), PYTHON_LOG=str(self.python_log),
        )

    def run_prep(self):
        return subprocess.run(['bash', str(REPO / 'prep_login.sh')], env=self.env,
                              text=True, capture_output=True)

    def assert_existing_files_preserved(self):
        self.assertEqual(self.first_shard.read_bytes(), b'completed shard')
        self.assertEqual(self.metadata.read_bytes(), b'download metadata')

    def test_partial_download_resumes_then_complete_directory_is_skipped(self):
        result = self.run_prep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('incomplete: config.json is absent', result.stdout)
        self.assertIn('retrying download in place', result.stdout)
        self.assertIn('Login-node setup complete', result.stdout)
        self.assert_existing_files_preserved()
        self.assertIn('prompt_mutation.prepare_rag_data', self.python_log.read_text())

        result = self.run_prep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('already staged, skipping download', result.stdout)
        self.assertEqual(len(self.download_log.read_text().splitlines()), 1)

    def test_failed_download_preserves_files_and_stops_preparation(self):
        self.env['STAGING_TEST_DOWNLOAD_FAIL'] = '1'
        result = self.run_prep()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Access denied (stub)', result.stderr)
        self.assertIn('model download failed; existing files remain', result.stderr)
        self.assertNotIn('Base prep complete', result.stdout)
        self.assertNotIn('prompt_mutation.prepare_rag_data', self.python_log.read_text())
        self.assert_existing_files_preserved()

    def test_successful_download_must_pass_completeness_check(self):
        (self.model / 'config.json').write_text('{}')
        self.env['STAGING_TEST_DOWNLOAD_INCOMPLETE'] = '1'
        result = self.run_prep()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('1 of 2 weight shard(s)', result.stdout)
        self.assertIn('download finished but', result.stderr)
        self.assertNotIn('prompt_mutation.prepare_rag_data', self.python_log.read_text())
        self.assert_existing_files_preserved()


if __name__ == '__main__':
    unittest.main()
