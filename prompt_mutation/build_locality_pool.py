"""Freeze five query variants per family and controlled adjacent-batch traces.

The new study has completed batch waves, bounded family lifetimes and no exact
request replay. It intentionally leaves the legacy mixed-traffic inputs alone.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import re

from .build_mixed_pool import (
    LAYOUTS, MUTATIONS, content_hash, file_hash,
    tokenizer_metadata as mixed_tokenizer_metadata,
)
from .prompt_generator import AlgorithmicMeaningPreservingMutator, RAGExample
from prompt_organization.layout_strategies import get_layout_strategy


PROTOCOL = 'controlled_locality'
CONCURRENCY_CAPS = (8, 16, 32, 64)
REUSE_PERCENTS = (20, 50, 80)
VARIANTS_PER_BASE = 5
MUTATION_COUNTS = {'typo': 2, 'query_formatting': 2, 'synonym_substitution': 1}


def tokenizer_metadata(tokenizer):
    return dict(mixed_tokenizer_metadata(tokenizer), add_special_tokens=False,
                bos_token_id=tokenizer.bos_token_id)


def encode_layouts(prompt, tokenizer):
    """The chat template owns BOS; encoding must not add it a second time."""
    layouts = {}
    for name in LAYOUTS:
        text = get_layout_strategy(name).organize_rag(prompt).prompt_text
        formatted = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False,
            add_generation_prompt=True)
        tokens = list(tokenizer.encode(formatted, add_special_tokens=False))
        if not tokens or tokens[0] != tokenizer.bos_token_id or tokens.count(tokenizer.bos_token_id) != 1:
            raise ValueError('The locality chat input must contain exactly one leading BOS token.')
        layouts[name] = {'prompt': text, 'prompt_token_ids': tokens,
                         'prompt_tokens': len(tokens), 'prompt_token_sha256': content_hash(tokens)}
    return layouts


def common_prefix(token_lists):
    first = token_lists[0]
    length = len(first)
    for tokens in token_lists[1:]:
        length = min(length, len(tokens))
        for i in range(length):
            if tokens[i] != first[i]:
                length = i
                break
    return first[:length]


def synonym_query(query):
    """Change one question predicate; never substitute words inside its subject.

    The broad legacy dictionary also rewrites entity/title words (for example,
    "Days of Our Lives"). This study admits only these anchored verb positions.
    """
    replacements = {'wrote': 'authored', 'writes': 'authors', 'built': 'constructed',
                    'begin': 'start', 'start': 'begin', 'end': 'finish', 'finish': 'end'}
    patterns = (r'^who (?P<verb>wrote|writes|built)(?=\s)',
                r'^when (?:did|does|do) .+ (?P<verb>begin|start|end|finish)(?=[?.!]*$)')
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            original = match.group('verb')
            replacement = replacements[original.lower()]
            if original.isupper():
                replacement = replacement.upper()
            elif original[0].isupper():
                replacement = replacement.capitalize()
            start, end = match.span('verb')
            return query[:start] + replacement + query[end:]
    raise ValueError('synonym_substitution: no eligible anchored question predicate.')


def variant_queries(example, seed):
    """All edits start from the original query, never from another variant."""
    mutator = AlgorithmicMeaningPreservingMutator(seed=seed)
    query = example.user_query
    synonym = synonym_query(query)
    typos = []
    for _ in range(64):
        changed = mutator._inject_typo(query)
        if changed != query and changed not in typos:
            typos.append(changed)
        if len(typos) == 2:
            break
    if len(typos) != 2:
        raise ValueError('Need two distinct typo variants.')
    boundaries = list(re.finditer(r'(?<=\S)\s+(?=\S)', query))
    if not boundaries:
        raise ValueError('Need an internal query whitespace boundary.')
    mutator.rng.shuffle(boundaries)
    formatting = []
    for match in boundaries:
        for whitespace in ('\n', '  '):
            changed = query[:match.start()] + whitespace + query[match.end():]
            if changed != query and changed not in formatting:
                formatting.append(changed)
            if len(formatting) == 2:
                break
        if len(formatting) == 2:
            break
    if len(formatting) != 2:
        raise ValueError('Need two distinct formatting variants.')
    return ([('typo', q) for q in typos]
            + [('query_formatting', q) for q in formatting]
            + [('synonym_substitution', synonym)])


def repeat_quota(batch_index, concurrency, reuse_percent):
    """Difference of rounded cumulative targets, avoiding per-batch bias."""
    now = (batch_index * concurrency * reuse_percent + 50) // 100
    before = ((batch_index - 1) * concurrency * reuse_percent + 50) // 100
    return now - before


def build_trace(families, concurrency, reuse_percent, total_requests=1024, order_seed=0):
    if (concurrency <= 0 or total_requests <= concurrency or total_requests % concurrency
            or reuse_percent not in REUSE_PERCENTS):
        raise ValueError('Use complete batches, at least two batches, and reuse 20/50/80.')
    ordered = list(families)
    random.Random(order_seed).shuffle(ordered)
    rng = random.Random(int(content_hash([order_seed, concurrency, reuse_percent]), 16))
    variants = {}
    for family in ordered:
        ids = list(family['variant_request_ids'])
        rng.shuffle(ids)
        variants[family['source_id']] = ids
    active, births, visits = [], {}, Counter()
    by_source = {f['source_id']: f for f in ordered}
    next_family = 0
    batches, all_ids = [], []
    for batch_index in range(total_requests // concurrency):
        num_reused = repeat_quota(batch_index, concurrency, reuse_percent) if batch_index else 0
        num_new = concurrency - num_reused
        if batch_index:
            # Randomize ties, then retire oldest contexts. This controlled
            # lifetime policy, not uniform subset sampling, keeps <=6 visits.
            retiring = list(active)
            rng.shuffle(retiring)
            retiring.sort(key=births.__getitem__)
            retired = set(retiring[:num_new])
            active = [source for source in active if source not in retired]
        if next_family + num_new > len(ordered):
            raise ValueError('Not enough fresh context families for this trace.')
        newcomers = ordered[next_family:next_family + num_new]
        next_family += num_new
        for family in newcomers:
            source = family['source_id']
            births[source] = batch_index
            active.append(source)
        ids = []
        for source in active:
            visit = visits[source]
            if visit == 0:
                rid = by_source[source]['base_request_id']
            else:
                if visit > len(variants[source]):
                    raise ValueError('Trace exhausted a family; exact request replay is forbidden.')
                rid = variants[source][visit - 1]
            visits[source] += 1
            ids.append(rid)
        rng.shuffle(ids)
        start = len(all_ids)
        all_ids.extend(ids)
        batches.append({'batch_index': batch_index, 'start_index': start,
                        'end_index': len(all_ids), 'request_ids': ids,
                        'num_reused': num_reused, 'num_new': num_new})
    repeated = sum(batch['num_reused'] for batch in batches)
    return {
        'concurrency': concurrency, 'reuse_percent': reuse_percent, 'order_seed': order_seed,
        'total_requests': total_requests, 'num_batches': len(batches), 'batches': batches,
        'request_ids': all_ids, 'trace_sha256': content_hash(all_ids),
        'membership_sha256': content_hash(sorted(all_ids)),
        'reused_requests': repeated, 'new_requests': next_family,
        'achieved_reuse_fraction': repeated / (total_requests - concurrency),
        'max_family_visits': max(visits.values()),
        'retention_rule': 'retire oldest families first; randomize age ties and batch order',
    }


def validate_trace(trace, by_id):
    size, total = trace['concurrency'], trace['total_requests']
    ids, batches = trace['request_ids'], trace['batches']
    if (size <= 0 or total <= size or total % size or len(ids) != total
            or len(set(ids)) != total or len(batches) != total // size
            or trace['num_batches'] != len(batches)
            or trace['reuse_percent'] not in REUSE_PERCENTS
            or trace['trace_sha256'] != content_hash(ids)
            or trace['membership_sha256'] != content_hash(sorted(ids))):
        raise ValueError('Invalid frozen locality trace shape, membership, or hash.')
    previous, seen, births = set(), set(), {}
    visits = Counter()
    repeated = 0
    for i, batch in enumerate(batches):
        batch_ids = ids[i * size:(i + 1) * size]
        if (batch['batch_index'] != i or batch['start_index'] != i * size
                or batch['end_index'] != (i + 1) * size or batch['request_ids'] != batch_ids):
            raise ValueError('Batch boundaries/order differ from the frozen trace.')
        sources = {by_id[rid]['source_id'] for rid in batch_ids}
        if len(sources) != size:
            raise ValueError('A batch contains a repeated context family.')
        overlap, newcomers = previous & sources, sources - previous
        expected = repeat_quota(i, size, trace['reuse_percent']) if i else 0
        if (len(overlap) != expected or batch['num_reused'] != expected
                or batch['num_new'] != size - expected or newcomers & seen):
            raise ValueError('Previous-batch quota or globally fresh family rule violated.')
        retired = previous - sources
        if overlap and retired and max(births[s] for s in retired) > min(births[s] for s in overlap):
            raise ValueError('The trace does not retire oldest families first.')
        for source in newcomers:
            births[source] = i
        for rid in batch_ids:
            row = by_id[rid]
            source = row['source_id']
            if ((source in newcomers and row['kind'] != 'base')
                    or (source in overlap and row['kind'] != 'variant')):
                raise ValueError('A first visit must use the base; retained visits must use variants.')
            visits[source] += 1
            if visits[source] > VARIANTS_PER_BASE + 1:
                raise ValueError('The trace exhausted a family.')
        repeated += expected
        seen |= sources
        previous = sources
    if (trace['reused_requests'] != repeated or trace['new_requests'] != len(seen)
            or trace['max_family_visits'] != max(visits.values())
            or trace['achieved_reuse_fraction'] != repeated / (total - size)
            or abs(100 * repeated - (total - size) * trace['reuse_percent']) > 50):
        raise ValueError('Trace aggregate reuse counts are inconsistent.')


def get_trace(manifest, concurrency, reuse_percent, order_seed=0):
    selected = [t for t in manifest['traces']
                if (t['concurrency'], t['reuse_percent'], t['order_seed'])
                == (concurrency, reuse_percent, order_seed)]
    if len(selected) != 1:
        raise ValueError('Expected one frozen trace for concurrency/reuse/seed.')
    return selected[0]


def validate_pool(manifest, rows):
    """Check token payloads and every trace before a matrix can be frozen."""
    if (manifest['protocol'] != PROTOCOL or manifest['schema_version'] != 1
            or manifest['layouts'] != list(LAYOUTS)
            or manifest['variants_per_base'] != VARIANTS_PER_BASE
            or manifest['tokenizer']['add_special_tokens'] is not False):
        raise ValueError('Expected the single-BOS controlled-locality pool format.')
    by_id = {row['request_id']: row for row in rows}
    if len(by_id) != len(rows) or len(rows) != manifest['num_requests']:
        raise ValueError('Duplicate or missing candidate request IDs.')
    grouped = defaultdict(list)
    bos = manifest['tokenizer']['bos_token_id']
    for row in rows:
        grouped[row['source_id']].append(row)
        for layout in LAYOUTS:
            payload = row['layouts'][layout]
            tokens = payload['prompt_token_ids']
            if (len(tokens) != payload['prompt_tokens'] or not tokens or tokens[0] != bos
                    or tokens.count(bos) != 1 or content_hash(tokens) != payload['prompt_token_sha256']
                    or len(tokens) + manifest['max_new_tokens'] > manifest['max_model_len']):
                raise ValueError('Invalid frozen token payload, context limit, or BOS count.')
    if (len(grouped) != manifest['num_bases'] or len(rows) != manifest['num_bases'] * 6
            or len(manifest['families']) != manifest['num_bases']
            or {f['source_id'] for f in manifest['families']} != set(grouped)
            or manifest['selected_source_ids'] != [f['source_id'] for f in manifest['families']]):
        raise ValueError('Frozen family counts/identities differ.')
    for family in manifest['families']:
        members = grouped[family['source_id']]
        bases = [r for r in members if r['kind'] == 'base']
        variants = [r for r in members if r['kind'] == 'variant']
        if (len(bases) != 1 or len(variants) != 5
                or bases[0]['request_id'] != family['base_request_id']
                or bases[0]['version_index'] != 0 or bases[0]['mutation_type'] != 'base'
                or {r['request_id'] for r in variants} != set(family['variant_request_ids'])
                or {r['version_index'] for r in members} != set(range(6))
                or Counter(r['mutation_type'] for r in variants) != MUTATION_COUNTS
                or len({r['context_sha256'] for r in members}) != 1
                or any(r['reference_answers'] != bases[0]['reference_answers'] for r in variants)):
            raise ValueError('A family does not contain its base and five distinct typed variants.')
        for layout in LAYOUTS:
            if len({r['layouts'][layout]['prompt_token_sha256'] for r in members}) != 6:
                raise ValueError('Two versions become identical model inputs.')
    for layout in LAYOUTS:
        prefixes = [r['layouts'][layout]['prompt_token_ids'] for r in rows]
        common = common_prefix(prefixes)
        if (manifest['common_prefix_token_ids'][layout] != common
                or manifest['common_prefix_tokens'][layout] != len(common)):
            raise ValueError('Common-header prefix differs from the frozen inputs.')
    keys = [(t['concurrency'], t['reuse_percent'], t['order_seed']) for t in manifest['traces']]
    expected = {(c, r, s) for c in manifest['concurrency_caps']
                for r in manifest['reuse_percents'] for s in manifest['order_seeds']}
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError('Missing or duplicate controlled-locality traces.')
    for trace in manifest['traces']:
        if trace['total_requests'] != manifest['total_requests']:
            raise ValueError('A trace differs from the requested total request count.')
        validate_trace(trace, by_id)
    return by_id


def load_pool(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    request_path = manifest_path.parent / manifest['requests_file']
    if file_hash(request_path) != manifest['requests_sha256']:
        raise ValueError('Frozen locality request file has changed.')
    with request_path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return manifest, validate_pool(manifest, rows)


def load_trace(manifest_path, concurrency, reuse_percent, order_seed=0):
    manifest, by_id = load_pool(manifest_path)
    trace = get_trace(manifest, concurrency, reuse_percent, order_seed)
    return manifest, trace, [by_id[rid] for rid in trace['request_ids']]


def build_pool(input_jsonl, output_dir, tokenizer, num_bases=1024, total_requests=1024,
               concurrency_caps=CONCURRENCY_CAPS, reuse_percents=REUSE_PERCENTS,
               order_seeds=(0,), mutation_seed=0, max_model_len=2048, max_new_tokens=64):
    caps, rates, seeds = list(concurrency_caps), list(reuse_percents), list(order_seeds)
    if (num_bases <= 0 or total_requests <= 0 or not caps or not rates or not seeds
            or len(set(caps)) != len(caps) or len(set(rates)) != len(rates)
            or len(set(seeds)) != len(seeds) or any(r not in REUSE_PERCENTS for r in rates)
            or any(c <= 0 or total_requests <= c or total_requests % c for c in caps)
            or max_new_tokens <= 0 or max_model_len <= max_new_tokens):
        raise ValueError('Invalid locality pool dimensions or model limits.')
    if not getattr(tokenizer, 'chat_template', None) or tokenizer.bos_token_id is None:
        raise ValueError('Use a staged chat tokenizer with a beginning-of-text token.')
    input_jsonl, output_dir = Path(input_jsonl), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Use a new immutable pool directory: {output_dir}')
    rows, families = [], []
    seen_bases, seen_contexts = set(), set()
    global_hashes = {name: set() for name in LAYOUTS}
    rejected = Counter()
    scanned = synonym_eligible = 0
    with input_jsonl.open() as stream:
        for input_index, line in enumerate(stream):
            if not line.strip():
                continue
            scanned += 1
            example = RAGExample(**json.loads(line))
            original = example.render()
            source_id, context_hash = content_hash(original), content_hash(example.retrieved_chunks)
            if source_id in seen_bases:
                rejected['duplicate_base'] += 1
                continue
            seen_bases.add(source_id)
            if context_hash in seen_contexts:
                rejected['duplicate_context'] += 1
                continue
            seed = int(content_hash([mutation_seed, source_id]), 16)
            try:
                variants = variant_queries(example, seed)
            except ValueError as error:
                reason = 'synonym_ineligible' if str(error).startswith('synonym_substitution:') else 'variant_ineligible'
                rejected[reason] += 1
                if reason != 'synonym_ineligible':
                    synonym_eligible += 1
                continue
            synonym_eligible += 1
            candidates = [('base', example.user_query)] + variants
            family_rows = []
            for version_index, (mutation, query) in enumerate(candidates):
                layouts = encode_layouts(replace(example, user_query=query).render(), tokenizer)
                family_rows.append({
                    'request_id': source_id + (':base' if version_index == 0 else f':v{version_index}'),
                    'source_id': source_id, 'context_sha256': context_hash,
                    'input_index': input_index, 'version_index': version_index,
                    'kind': 'base' if version_index == 0 else 'variant',
                    'mutation_type': mutation, 'user_query': query,
                    'reference_answers': example.reference_answers,
                    'workload': 'rag', 'semantic_class': 'meaning_preserving',
                    'generation_class': 'algorithmic', 'layouts': layouts,
                })
            if any(p['prompt_tokens'] + max_new_tokens > max_model_len
                   for row in family_rows for p in row['layouts'].values()):
                rejected['family_token_limit'] += 1
                continue
            if any(len({r['layouts'][name]['prompt_token_sha256'] for r in family_rows}) != 6
                   for name in LAYOUTS):
                rejected['token_duplicate_variant'] += 1
                continue
            if any(r['layouts'][name]['prompt_token_sha256'] in global_hashes[name]
                   for r in family_rows for name in LAYOUTS):
                rejected['duplicate_model_input'] += 1
                continue
            seen_contexts.add(context_hash)
            for name in LAYOUTS:
                global_hashes[name].update(r['layouts'][name]['prompt_token_sha256'] for r in family_rows)
            rows.extend(family_rows)
            families.append({'source_id': source_id, 'base_request_id': family_rows[0]['request_id'],
                             'variant_request_ids': [r['request_id'] for r in family_rows[1:]]})
            if len(families) == num_bases:
                break
    if len(families) != num_bases:
        raise ValueError(f'Need {num_bases} eligible families; found {len(families)} after {scanned} inputs. '
                         f'Rejections: {dict(rejected)}')
    traces = [build_trace(families, c, r, total_requests, s)
              for c in caps for r in rates for s in seeds]
    shared = {name: common_prefix([r['layouts'][name]['prompt_token_ids'] for r in rows]) for name in LAYOUTS}
    sources = [Path(__file__), Path(__file__).with_name('build_mixed_pool.py'),
               Path(__file__).with_name('prompt_generator.py'),
               Path(__file__).resolve().parents[1] / 'prompt_organization/layout_strategies.py']
    repository = Path(__file__).resolve().parents[1]
    manifest = {
        'schema_version': 1, 'protocol': PROTOCOL, 'num_bases': num_bases,
        'variants_per_base': VARIANTS_PER_BASE, 'num_requests': len(rows),
        'total_requests': total_requests, 'layouts': list(LAYOUTS), 'mutation_types': list(MUTATIONS),
        'mutation_counts_per_family': dict(MUTATION_COUNTS), 'mutation_seed': mutation_seed,
        'concurrency_caps': caps, 'reuse_percents': rates, 'order_seeds': seeds,
        'families': families, 'selected_source_ids': [f['source_id'] for f in families],
        'traces': traces, 'common_prefix_token_ids': shared,
        'common_prefix_tokens': {name: len(tokens) for name, tokens in shared.items()},
        'tokenizer': tokenizer_metadata(tokenizer), 'max_model_len': max_model_len,
        'max_new_tokens': max_new_tokens,
        'input': {'path': str(input_jsonl.resolve()), 'sha256': file_hash(input_jsonl)},
        'selection': {'scanned_inputs': scanned, 'rejections': dict(rejected),
                      'synonym_eligible_inputs': synonym_eligible,
                      'selected_families': len(families),
                      'synonym_policy': 'One anchored question predicate: leading who wrote/writes/built, '
                                        'or final begin/start/end/finish in when did/does/do questions.',
                      'note': 'Eligibility-filtered question subset; entity/title words are not dictionary-rewritten. '
                              'Edits are intended to preserve meaning, not guaranteed to preserve model answer quality.'},
        'source_sha256': {str(p.resolve().relative_to(repository)): file_hash(p) for p in sources},
        'requests_file': 'requests.jsonl',
    }
    validate_pool(manifest, rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    requests_path = output_dir / manifest['requests_file']
    with requests_path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest['requests_sha256'] = file_hash(requests_path)
    manifest_path = output_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tokenizer-path', required=True)
    parser.add_argument('--num-bases', type=int, default=1024)
    parser.add_argument('--total-requests', type=int, default=1024)
    parser.add_argument('--concurrency-caps', type=int, nargs='+', default=list(CONCURRENCY_CAPS))
    parser.add_argument('--reuse-percents', type=int, nargs='+', default=list(REUSE_PERCENTS))
    parser.add_argument('--order-seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--mutation-seed', type=int, default=0)
    parser.add_argument('--max-model-len', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    print(build_pool(args.input_jsonl, args.output_dir, tokenizer,
                     num_bases=args.num_bases, total_requests=args.total_requests,
                     concurrency_caps=args.concurrency_caps, reuse_percents=args.reuse_percents,
                     order_seeds=args.order_seeds, mutation_seed=args.mutation_seed,
                     max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens))


if __name__ == '__main__':
    main()

