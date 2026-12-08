"""Admission and sequential populate-then-query execution (one GPU, full attention)."""

import hashlib
import json
import random

from .quality_metrics import score_answer

PROTOCOL = 'populate_then_query'


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'))
                          .encode()).hexdigest()


class PrefixBlocks:
    """Intern full blocks by (parent prefix, tokens), in O(total prompt tokens)."""

    def __init__(self, block_size):
        self.block_size = block_size
        self.nodes = {}

    def add(self, tokens):
        parent = 0
        blocks = []
        for start in range(0, len(tokens) - self.block_size + 1, self.block_size):
            key = (parent, tuple(tokens[start:start + self.block_size]))
            parent = self.nodes.setdefault(key, len(self.nodes) + 1)
            blocks.append(parent)
        return blocks

    def cached_tokens(self, tokens):
        parent = 0
        count = 0
        # The last prompt token must be recomputed for logits. V1 rounds the
        # hit down to a full block when the prompt is exactly block aligned.
        for start in range(0, len(tokens) - self.block_size, self.block_size):
            key = (parent, tuple(tokens[start:start + self.block_size]))
            if key not in self.nodes:
                break
            parent = self.nodes[key]
            count += self.block_size
        return count


def prepare_layout(records, backend):
    """One base and one mutation per source; no pairwise control expansion."""
    prepared = {}
    for rec in records:
        if rec.prompt_id in prepared:
            raise ValueError(f'Duplicate source ID: {rec.prompt_id}')
        references = rec.metadata.get('reference_answers') if rec.workload == 'rag' else None
        prepared[rec.prompt_id] = {
            'source_id': rec.prompt_id, 'workload': rec.workload,
            'mutation_type': rec.mutation_type, 'semantic_class': rec.semantic_class,
            'population': backend.prompt_token_ids(rec.base_prompt),
            'query': backend.prompt_token_ids(rec.mutated_prompt),
            'population_references': references,
            'query_references': references if rec.semantic_class == 'meaning_preserving' else None,
        }
    return prepared


def admission_costs(layouts, block_size, max_new_tokens, max_model_len):
    costs = {}
    for name, records in layouts.items():
        trie = PrefixBlocks(block_size)
        costs[name] = {}
        for source_id, record in records.items():
            blocks = set()
            private = 0
            for phase in ('population', 'query'):
                tokens = record[phase]
                if not tokens or len(tokens) + max_new_tokens > max_model_len:
                    raise ValueError(f'{name}/{source_id}/{phase} exceeds the context limit '
                                     'including maximum generation, or is empty.')
                blocks.update(trie.add(tokens))
                # Retain every generated suffix, even after the request finishes.
                # Round each suffix separately. One extra block per request
                # covers duplicate final-block recomputation on a full hit.
                private += (len(tokens) % block_size + max_new_tokens + block_size - 1) // block_size + 1
            costs[name][source_id] = (blocks, private)
    return costs


def select_batches(layouts, capacity, max_new_tokens, max_records=None,
                   selected_batches=None, batch_all=False):
    """Partition a fixed random order into common all-fit batches, or verify it.

    Costs are computed once. A source appears in exactly one batch. Larger
    budgets verify saved boundaries instead of merging or enlarging batches.
    Without batch_all, stop after the first fitting batch (the original pilot).
    """
    names = list(layouts)
    source_ids = sorted(layouts[names[0]])
    if not source_ids or any(set(layouts[n]) != set(source_ids) for n in names):
        raise ValueError('Layouts must have identical nonempty source ID sets.')
    costs = admission_costs(layouts, capacity['block_size_tokens'], max_new_tokens,
                            capacity['max_model_len'])
    available = capacity['num_gpu_blocks'] - capacity['reserved_blocks']
    fixed = selected_batches is not None
    candidates = [sid for batch in selected_batches for sid in batch] if fixed else source_ids
    if not fixed:
        random.Random(0).shuffle(candidates)
        if max_records is not None:
            candidates = candidates[:max_records]
    if (not candidates or (fixed and any(not batch for batch in selected_batches))
            or len(set(candidates)) != len(candidates) or not set(candidates) <= set(source_ids)):
        raise ValueError('Saved selection contains duplicate or unknown sources.')
    batches, bounds = [], []

    def record_batch(ids, blocks, private):
        batches.append(ids)
        bounds.append({n: {
            'unique_prompt_blocks': len(blocks[n]), 'private_tail_and_decode_blocks': private[n],
            'required_blocks': len(blocks[n]) + private[n], 'available_blocks': available,
            'required_bytes': (len(blocks[n]) + private[n]) * capacity['bytes_per_block'],
        } for n in names})

    for group in selected_batches if fixed else [candidates]:
        blocks = {n: set() for n in names}
        private = dict.fromkeys(names, 0)
        admitted = []
        for source_id in group:
            needed = {n: len(blocks[n]) + len(costs[n][source_id][0] - blocks[n]) + private[n]
                      + costs[n][source_id][1] for n in names}
            if any(value > available for value in needed.values()):
                if fixed:
                    raise ValueError('Saved working set does not fit this allocated KV pool. '
                                     'Create a smaller common selection and rerun all conditions.')
                if admitted:
                    if not batch_all:
                        break
                    record_batch(admitted, blocks, private)
                    blocks = {n: set() for n in names}
                    private = dict.fromkeys(names, 0)
                    admitted = []
                if any(len(costs[n][source_id][0]) + costs[n][source_id][1] > available
                       for n in names):
                    raise ValueError(f'KV pool cannot admit complete source pair {source_id}.')
            admitted.append(source_id)
            for name in names:
                blocks[name].update(costs[name][source_id][0])
                private[name] += costs[name][source_id][1]
        record_batch(admitted, blocks, private)
    return batches, bounds


def select_sources(layouts, capacity, max_new_tokens, max_records=None, selected_ids=None):
    """Select the original single-trial working set."""
    batches, bounds = select_batches(
        layouts, capacity, max_new_tokens, max_records,
        [selected_ids] if selected_ids is not None else None,
    )
    return batches[0], bounds[0]


def combine_evidence(evidence):
    """Keep failed/unknown checks visible when combining independent batches."""
    combined = dict(evidence[0])
    for key in ('cache_reset_succeeded', 'reuse_telemetry_complete',
                'retention_checks_passed', 'cache_off_zero_hits'):
        values = [item[key] for item in evidence]
        combined[key] = None if all(v is None for v in values) else all(v is True for v in values)
    combined['requests_with_guaranteed_hits'] = sum(
        item['requests_with_guaranteed_hits'] for item in evidence)
    return combined


def make_trace(records, source_ids, order_seed):
    order = list(source_ids)
    random.Random(order_seed).shuffle(order)
    return [(phase, records[source_id]) for phase in ('population', 'query')
            for source_id in order]


def run_trial(backend, trace, block_size):
    reset = None
    if backend.enable_prefix_caching:
        if not backend.reset_prefix_cache():
            raise RuntimeError('Prefix-cache reset failed before population.')
        reset = True
    seen = PrefixBlocks(block_size)
    rows = []
    for event_index, (phase, record) in enumerate(trace):
        tokens = record[phase]
        expected = seen.cached_tokens(tokens) if backend.enable_prefix_caching else 0
        result = backend.generate_token_ids(tokens, request_id=f'{phase}::{record["source_id"]}')
        actual = result.num_cached_tokens
        if actual is None:
            raise RuntimeError('Engine did not report num_cached_tokens; retention is unverified.')
        if result.prompt_tokens != len(tokens):
            raise RuntimeError('Engine prompt token count differs from the admitted trace.')
        if (actual < expected or actual > len(tokens) - 1
                or (not backend.enable_prefix_caching and actual != 0)
                or (event_index == 0 and actual != 0)):
            raise RuntimeError(f'Cache retention/isolation check failed at {phase}/{record["source_id"]}: '
                               f'expected at least {expected} cached tokens, observed {actual}.')
        if result.output_tokens is None or not 0 < result.output_tokens <= backend.max_new_tokens:
            raise RuntimeError('Missing or out-of-bound generated token count.')
        rows.append({
            'protocol': PROTOCOL, 'event_index': event_index, 'phase': phase,
            'source_id': record['source_id'], 'workload': record['workload'],
            'mutation_type': record['mutation_type'], 'semantic_class': record['semantic_class'],
            'prompt_token_sha256': content_hash(tokens),
            'guaranteed_cached_tokens': expected,
            'reference_answers': record[phase + '_references'],
            'answer_quality': score_answer(result.text, record[phase + '_references']),
            'result': result.to_dict(),
        })
        seen.add(tokens)
    return rows, {
        'cache_reset_succeeded': reset,
        'reuse_telemetry_complete': True,
        'retention_checks_passed': True if backend.enable_prefix_caching else None,
        'cache_off_zero_hits': True if not backend.enable_prefix_caching else None,
        'requests_with_guaranteed_hits': sum(r['guaranteed_cached_tokens'] > 0 for r in rows),
        'eviction_events': None,
        'note': 'Conservative capacity bound plus per-request lower-bound hit checks; '
                'eviction events are not measured. Extra hits from generated tokens are allowed.',
    }
