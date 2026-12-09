"""Freeze nested RAG request pools and random traces for the mixed-traffic study.

Only prepared RAG JSONL and a locally staged tokenizer are read. No data or model
is downloaded. ``requests.jsonl`` stores each request once, including the exact
chat-templated token IDs for both layouts. ``manifest.json`` selects and orders
those IDs independently of cache mode or concurrency. A fresh output directory
is required so a running experiment's inputs cannot be overwritten.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .prompt_generator import AlgorithmicMeaningPreservingMutator, RAGExample
from prompt_organization.layout_strategies import get_layout_strategy


LAYOUTS = ('original', 'stable_first_blind')
MUTATIONS = ('typo', 'query_formatting', 'synonym_substitution')
PROTOCOL = 'mixed_traffic'


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encode_layouts(prompt, tokenizer):
    """Match BackendBase.format_prompt + VLLMBackend.prompt_token_ids exactly."""
    layouts = {}
    for name in LAYOUTS:
        text = get_layout_strategy(name).organize_rag(prompt).prompt_text
        formatted = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False,
            add_generation_prompt=True,
        )
        tokens = list(tokenizer.encode(formatted, add_special_tokens=True))
        layouts[name] = {
            'prompt': text, 'prompt_token_ids': tokens,
            'prompt_tokens': len(tokens), 'prompt_token_sha256': content_hash(tokens),
        }
    return layouts


def tokenizer_metadata(tokenizer):
    """Record local tokenizer assets; frozen IDs remain the authoritative inputs."""
    root = Path(tokenizer.name_or_path)
    names = ('tokenizer.json', 'tokenizer.model', 'tokenizer_config.json',
             'special_tokens_map.json', 'added_tokens.json', 'vocab.json',
             'merges.txt', 'chat_template.jinja', 'config.json')
    return {
        'name_or_path': str(root), 'class': type(tokenizer).__name__,
        'chat_template_sha256': content_hash(tokenizer.chat_template),
        'files_sha256': {name: file_hash(root / name) for name in names
                         if (root / name).is_file()},
        'add_special_tokens': True, 'add_generation_prompt': True,
    }


def build_pool(input_jsonl, output_dir, tokenizer, num_bases=4000,
               augmentation_counts=(1000, 2000, 3000, 4000), mutation_seed=0,
               order_seeds=(0, 1, 2), max_model_len=2048, max_new_tokens=64):
    """Build a complete frozen pool, or fail without silently reducing its size.

    Bases are the first distinct, eligible prepared inputs. Every selected base
    must support a token-valid typo and formatting variant; synonym assignments
    are drawn from the eligible subset. Eligibility filtering is recorded.
    Prefixes of the round-robin variant list have mutation counts differing by
    at most one. The actual request traces are uniformly shuffled afterward.
    """
    counts = list(augmentation_counts)
    seeds = list(order_seeds)
    if (num_bases <= 0 or counts != sorted(set(counts)) or not counts
            or counts[0] <= 0 or counts[-1] != num_bases):
        raise ValueError('Use increasing positive augmentation counts ending at num_bases.')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('At least one distinct order seed is required.')
    if max_new_tokens <= 0 or max_model_len <= max_new_tokens:
        raise ValueError('The context cap must leave positive space for prompt tokens.')
    if not getattr(tokenizer, 'chat_template', None):
        raise ValueError('The mixed study requires the staged model chat tokenizer.')
    input_jsonl, output_dir = Path(input_jsonl), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Use a new output directory: {output_dir}')

    candidates, seen = [], set()
    rejected = Counter()
    scanned = 0
    with input_jsonl.open() as stream:
        for input_index, line in enumerate(stream):
            if not line.strip():
                continue
            scanned += 1
            example = RAGExample(**json.loads(line))
            base_prompt = example.render()
            source_id = content_hash(base_prompt)
            if source_id in seen:
                rejected['duplicate_base'] += 1
                continue
            seen.add(source_id)
            base_layouts = encode_layouts(base_prompt, tokenizer)
            if any(item['prompt_tokens'] + max_new_tokens > max_model_len
                   for item in base_layouts.values()):
                rejected['base_token_limit'] += 1
                continue
            variants = {}
            for mutation in MUTATIONS:
                seed = int(content_hash([mutation_seed, source_id, mutation]), 16)
                mutator = AlgorithmicMeaningPreservingMutator(seed=seed)
                # Ineligible questions are expected inputs (e.g. no synonym key).
                try:
                    record = mutator.mutate_rag(example, mutation)
                except ValueError:
                    rejected[mutation + '_ineligible'] += 1
                    continue
                if record.mutated_prompt == base_prompt:
                    rejected[mutation + '_noop'] += 1
                    continue
                layouts = encode_layouts(record.mutated_prompt, tokenizer)
                if any(item['prompt_tokens'] + max_new_tokens > max_model_len
                       for item in layouts.values()):
                    rejected[mutation + '_token_limit'] += 1
                    continue
                if any(layouts[name]['prompt_token_ids'] == base_layouts[name]['prompt_token_ids']
                       for name in LAYOUTS):
                    rejected[mutation + '_token_noop'] += 1
                    continue
                variants[mutation] = layouts
            if not all(name in variants for name in MUTATIONS[:2]):
                rejected['base_missing_typo_or_formatting'] += 1
                continue
            candidates.append({
                'source_id': source_id, 'input_index': input_index,
                'example': example, 'base': base_layouts, 'variants': variants,
            })
            if len(candidates) == num_bases:
                break
    if len(candidates) != num_bases:
        raise ValueError(f'Need {num_bases} valid bases; found {len(candidates)} after '
                         f'{scanned} inputs. Prepare more examples. Rejections: {dict(rejected)}')

    target_counts = Counter(MUTATIONS[i % len(MUTATIONS)] for i in range(num_bases))
    eligible = [c for c in candidates if 'synonym_substitution' in c['variants']]
    needed = target_counts['synonym_substitution']
    if len(eligible) < needed:
        raise ValueError(f'Balanced pool needs {needed} synonym-eligible bases; only '
                         f'{len(eligible)} of the selected {num_bases} qualify. '
                         'Pool sizes were not reduced; revise the prepared base selection.')
    rng = random.Random(mutation_seed)
    rng.shuffle(eligible)
    assigned = {c['source_id']: 'synonym_substitution' for c in eligible[:needed]}
    remaining = [c for c in candidates if c['source_id'] not in assigned]
    rng.shuffle(remaining)
    for i, candidate in enumerate(remaining):
        assigned[candidate['source_id']] = (
            'query_formatting' if i < target_counts['query_formatting'] else 'typo')

    rows, variant_ids = [], {name: [] for name in MUTATIONS}
    base_ids = []
    for candidate in candidates:
        source_id = candidate['source_id']
        mutation = assigned[source_id]
        common = {
            'source_id': source_id, 'input_index': candidate['input_index'],
            'reference_answers': candidate['example'].reference_answers,
            'workload': 'rag', 'semantic_class': 'meaning_preserving',
            'generation_class': 'algorithmic',
        }
        base_id = source_id + ':base'
        variant_id = source_id + ':' + mutation
        base_ids.append(base_id)
        variant_ids[mutation].append(variant_id)
        rows.extend([
            dict(common, request_id=base_id, kind='base', mutation_type='base',
                 layouts=candidate['base']),
            dict(common, request_id=variant_id, kind='variant', mutation_type=mutation,
                 layouts=candidate['variants'][mutation]),
        ])
    for values in variant_ids.values():
        rng.shuffle(values)
    ordered_variants = [variant_ids[MUTATIONS[i % 3]][i // 3] for i in range(num_bases)]
    pools = []
    for count in counts:
        members = base_ids + ordered_variants[:count]
        traces = []
        for order_seed in seeds:
            order = list(members)
            random.Random(order_seed).shuffle(order)
            traces.append({'order_seed': order_seed, 'request_ids': order,
                           'trace_sha256': content_hash(order)})
        pools.append({
            'pool_size': len(members), 'num_bases': num_bases, 'num_variants': count,
            'mutation_counts': dict(Counter(MUTATIONS[i % 3] for i in range(count))),
            'request_ids': members, 'membership_sha256': content_hash(sorted(members)),
            'traces': traces,
        })

    manifest = {
        'schema_version': 1, 'protocol': PROTOCOL, 'num_bases': num_bases,
        'num_requests': len(rows), 'layouts': list(LAYOUTS),
        'mutation_types': list(MUTATIONS), 'mutation_seed': mutation_seed,
        'selected_source_ids': [c['source_id'] for c in candidates],
        'input': {'path': str(input_jsonl.resolve()), 'sha256': file_hash(input_jsonl)},
        'tokenizer': tokenizer_metadata(tokenizer),
        'max_model_len': max_model_len, 'max_new_tokens': max_new_tokens,
        'selection': {'scanned_inputs': scanned, 'rejections': dict(rejected),
                      'synonym_eligible_bases': len(eligible),
                      'assigned_mutation_counts': dict(target_counts)},
        'pools': pools,
        'source_sha256': {
            str(path.relative_to(Path(__file__).resolve().parents[1])): file_hash(path)
            for path in [Path(__file__).resolve(),
                         Path(__file__).with_name('prompt_generator.py').resolve(),
                         Path(__file__).resolve().parents[1] / 'prompt_organization/layout_strategies.py']
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    requests_path = output_dir / 'requests.jsonl'
    with requests_path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest['requests_file'] = requests_path.name
    manifest['requests_sha256'] = file_hash(requests_path)
    manifest_path = output_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', required=True, help='Prepared RAG examples; no download.')
    parser.add_argument('--output-dir', required=True, help='New immutable pool directory.')
    parser.add_argument('--tokenizer-path', required=True, help='Locally staged model tokenizer.')
    parser.add_argument('--num-bases', type=int, default=4000)
    parser.add_argument('--augmentation-counts', type=int, nargs='+', default=[1000, 2000, 3000, 4000])
    parser.add_argument('--mutation-seed', type=int, default=0)
    parser.add_argument('--order-seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    print(build_pool(args.input_jsonl, args.output_dir, tokenizer,
                     num_bases=args.num_bases, augmentation_counts=args.augmentation_counts,
                     mutation_seed=args.mutation_seed, order_seeds=args.order_seeds,
                     max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens))


if __name__ == '__main__':
    main()
