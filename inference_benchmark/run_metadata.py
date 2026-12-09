"""Offline provenance captured once per engine, outside measured requests."""

from datetime import datetime, timezone
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import subprocess


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _command(args, cwd=None):
    # Git and nvidia-smi can be absent in a source archive or on a CPU laptop.
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _local_model_metadata(identifier):
    root = Path(identifier)
    names = ('config.json', 'generation_config.json', 'tokenizer_config.json',
             'tokenizer.json', 'tokenizer.model', 'special_tokens_map.json',
             'chat_template.jinja', 'model.safetensors.index.json')
    hashes = {name: file_sha256(root / name) for name in names if (root / name).is_file()}
    # Hugging Face local-dir downloads record the commit in this metadata file.
    download_metadata = root / '.cache/huggingface/download/config.json.metadata'
    revision = None
    if download_metadata.is_file():
        lines = download_metadata.read_text().splitlines()
        revision = lines[0] if lines else None
    elif 'snapshots' in root.resolve().parts:
        parts = root.resolve().parts
        index = parts.index('snapshots') + 1
        revision = parts[index] if index < len(parts) else None
    return {'identifier': identifier, 'recorded_hf_revision': revision,
            'metadata_sha256': hashes,
            'note': 'Local metadata only; weight contents are not hashed. Missing revision is unknown.'}


def capture_run_metadata(config, repo_root=None):
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[1]
    revision = _command(['git', 'rev-parse', 'HEAD'], cwd=root)
    status = _command(['git', 'status', '--porcelain'], cwd=root)
    # Include untracked source files too: HEAD alone does not describe an
    # uncommitted research checkout. Exclude data, weights, and generated output.
    sources = _command(['git', 'ls-files', '--cached', '--others', '--exclude-standard',
                        '-z', '--', '*.py', '*.sh', 'requirements*.txt'], cwd=root)
    source_hashes = {
        name: file_sha256(root / name)
        for name in sorted(set(sources.split('\0'))) if name and (root / name).is_file()
    } if sources is not None else None
    versions = {}
    for package in ('vllm', 'torch', 'transformers', 'datasets', 'numpy', 'pandas'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    gpu_inventory = _command([
        'nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
        '--format=csv,noheader',
    ])
    return {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'run_id': os.environ.get('RUN_ID') or None,
        'git_revision': revision, 'git_dirty': bool(status) if status is not None else None,
        'source_sha256': source_hashes,
        'input_sha256': {task.mutation_jsonl_path: file_sha256(task.mutation_jsonl_path)
                         for task in config.dataset.layout_tasks},
        'model': _local_model_metadata(config.backend.model_name),
        'tokenizer': _local_model_metadata(config.backend.tokenizer_path or config.backend.model_name),
        'python_version': platform.python_version(), 'package_versions': versions,
        'gpu_inventory_csv': gpu_inventory,
        'gpu_inventory_columns': ['index', 'name', 'uuid', 'memory.total [MiB]', 'driver_version'],
        # nvidia-smi may list the whole node. Keep allocation/visibility alongside it.
        'allocation': {key: os.environ.get(key) for key in
                       ('SLURM_CLUSTER_NAME', 'SLURM_JOB_ID', 'SLURM_JOB_NODELIST',
                        'SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID',
                        'SLURM_JOB_GPUS', 'CUDA_VISIBLE_DEVICES')},
        'case_selection_seed': 0, 'order_seed': config.dataset.order_seed,
    }
