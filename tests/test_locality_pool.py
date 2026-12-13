import copy
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from prompt_mutation.build_locality_pool import (
    CONCURRENCY_CAPS, LAYOUTS, MUTATION_COUNTS, REUSE_PERCENTS,
    build_pool, build_trace, content_hash, get_trace, load_pool, load_trace,
    synonym_query, validate_trace,
)
from prompt_mutation.prompt_generator import RAGExample


class ChatTokenizer:
    """The template already inserts BOS, as the real Llama template does."""
    name_or_path = 'fixture-tokenizer'
    bos_token_id = 1
    chat_template = 'BOS<user>{{content}}</user><assistant>'

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return '\0<user>' + messages[0]['content'] + '</user><assistant>'

    def encode(self, text, add_special_tokens=True):
        return ([self.bos_token_id] if add_special_tokens else []) + [ord(c) + 1 for c in text]


def examples(count):
    return [RAGExample(
        system_instruction='Use the supplied passages.',
        user_query=f'When did the event number {i} begin?',
        retrieved_chunks=[f'Passage {i} says it began in 1990.',
                          f'Another passage for event {i}.', 'A third passage.'],
        output_instruction='Answer briefly.', reference_answers=['1990'])
        for i in range(count)]


def write_examples(path, records):
    path.write_text(''.join(json.dumps(asdict(record)) + '\n' for record in records))


def synthetic_families(count):
    families, by_id = [], {}
    for i in range(count):
        source = f'family-{i:04}'
        ids = [source + ':base'] + [source + f':v{v}' for v in range(1, 6)]
        families.append({'source_id': source, 'base_request_id': ids[0],
                         'variant_request_ids': ids[1:]})
        for v, rid in enumerate(ids):
            by_id[rid] = {'request_id': rid, 'source_id': source,
                         'kind': 'base' if v == 0 else 'variant'}
    return families, by_id


class LocalityPoolTests(unittest.TestCase):
    def test_synonyms_only_change_anchored_predicates_and_preserve_titles(self):
        cases = {
            'who wrote days of our lives': 'who authored days of our lives',
            'who writes a tale about when things end': 'who authors a tale about when things end',
            'Who Built the House of the Rising Sun?': 'Who Constructed the House of the Rising Sun?',
            'when did the series days of our lives begin?': 'when did the series days of our lives start?',
            'when does the show the end start': 'when does the show the end begin',
            'when did the war start and end': 'when did the war start and finish',
            'WHEN DO THE CLASSES FINISH?': 'WHEN DO THE CLASSES END?',
        }
        for original, expected in cases.items():
            with self.subTest(query=original):
                self.assertEqual(synonym_query(original), expected)
        for query in ('who is abby on days of our lives',
                      'who plays the daughter in one day at a time',
                      'what is the title of when does the show end',
                      'who is the author of lives', 'when did the show begin airing'):
            with self.subTest(query=query):
                with self.assertRaisesRegex(ValueError, 'synonym_substitution:'):
                    synonym_query(query)

    def test_pool_roundtrip_preserves_passages_and_single_bos(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = examples(32)
            write_examples(root / 'input.jsonl', records)
            options = dict(num_bases=32, total_requests=32, concurrency_caps=(4, 8),
                           reuse_percents=REUSE_PERCENTS, order_seeds=(0,), mutation_seed=9)
            path = build_pool(root / 'input.jsonl', root / 'pool', ChatTokenizer(), **options)
            manifest, by_id = load_pool(path)
            self.assertEqual(manifest['num_bases'], 32)
            self.assertEqual(manifest['num_requests'], 192)
            self.assertEqual(manifest['variants_per_base'], 5)
            self.assertIs(manifest['tokenizer']['add_special_tokens'], False)
            self.assertEqual(manifest['selection']['rejections'], {})
            self.assertEqual(Counter(r['mutation_type'] for r in by_id.values()),
                             {'base': 32, 'typo': 64, 'query_formatting': 64,
                              'synonym_substitution': 32})
            for family in manifest['families']:
                base = by_id[family['base_request_id']]
                members = [base] + [by_id[rid] for rid in family['variant_request_ids']]
                self.assertEqual(Counter(r['mutation_type'] for r in members[1:]), MUTATION_COUNTS)
                self.assertEqual(len({r['user_query'] for r in members}), 6)
                for row in members:
                    original = records[row['input_index']]
                    self.assertEqual(row['reference_answers'], original.reference_answers)
                    self.assertEqual(row['context_sha256'], content_hash(original.retrieved_chunks))
                    if row['mutation_type'] == 'query_formatting':
                        self.assertEqual(row['user_query'].split(), original.user_query.split())
                    for name in LAYOUTS:
                        payload = row['layouts'][name]
                        self.assertEqual(payload['prompt_token_ids'].count(ChatTokenizer.bos_token_id), 1)
                        self.assertEqual(payload['prompt_token_ids'][0], ChatTokenizer.bos_token_id)
                        self.assertIn(row['user_query'], payload['prompt'])
                        self.assertIn(original.system_instruction, payload['prompt'])
                        self.assertIn(original.output_instruction, payload['prompt'])
                        for passage in original.retrieved_chunks:
                            self.assertIn(passage, payload['prompt'])
                        query_first = payload['prompt'].index('User Question:') < payload['prompt'].index('Retrieved Context:')
                        self.assertEqual(query_first, name == 'original')
                for name in LAYOUTS:
                    self.assertEqual(len({r['layouts'][name]['prompt_token_sha256'] for r in members}), 6)
            for name in LAYOUTS:
                shared = manifest['common_prefix_token_ids'][name]
                tokens = [r['layouts'][name]['prompt_token_ids'] for r in by_id.values()]
                self.assertTrue(all(t[:len(shared)] == shared for t in tokens))
                self.assertGreater(len({t[len(shared)] for t in tokens}), 1)
            for cap in (4, 8):
                for rate in REUSE_PERCENTS:
                    loaded, trace, ordered = load_trace(path, cap, rate)
                    self.assertEqual(loaded, manifest)
                    self.assertEqual(get_trace(manifest, cap, rate), trace)
                    self.assertEqual([r['request_id'] for r in ordered], trace['request_ids'])
                    self.assertEqual(len(ordered), 32)
            again = build_pool(root / 'input.jsonl', root / 'again', ChatTokenizer(), **options)
            self.assertEqual(path.read_bytes(), again.read_bytes())
            self.assertEqual((path.parent / 'requests.jsonl').read_bytes(),
                             (again.parent / 'requests.jsonl').read_bytes())
            with self.assertRaises(FileExistsError):
                build_pool(root / 'input.jsonl', root / 'pool', ChatTokenizer(), **options)

    def test_all_production_traces_have_exact_length_locality_and_no_exhaustion(self):
        families, by_id = synthetic_families(1024)
        for seed in (0, 7):
            for cap in CONCURRENCY_CAPS:
                for rate in REUSE_PERCENTS:
                    with self.subTest(seed=seed, cap=cap, rate=rate):
                        trace = build_trace(families, cap, rate, 1024, seed)
                        validate_trace(trace, by_id)
                        self.assertEqual(len(trace['request_ids']), 1024)
                        self.assertEqual(len(set(trace['request_ids'])), 1024)
                        self.assertEqual(len(trace['batches']), 1024 // cap)
                        self.assertLessEqual(trace['max_family_visits'], 5 if rate == 80 else 2)
                        expected_new = {8: {20: 821, 50: 516, 80: 211},
                                        16: {20: 822, 50: 520, 80: 218},
                                        32: {20: 826, 50: 528, 80: 230},
                                        64: {20: 832, 50: 544, 80: 256}}
                        self.assertEqual(trace['new_requests'], expected_new[cap][rate])
                        self.assertEqual(trace['new_requests'] + trace['reused_requests'], 1024)
                        self.assertLessEqual(abs(trace['reused_requests'] - (1024 - cap) * rate / 100), .5)
                        previous, all_seen = set(), set()
                        for i, batch in enumerate(trace['batches']):
                            sources = {by_id[rid]['source_id'] for rid in batch['request_ids']}
                            self.assertEqual(len(sources), cap)
                            self.assertEqual(len(previous & sources), batch['num_reused'])
                            self.assertFalse((sources - previous) & all_seen)
                            all_seen |= sources
                            previous = sources
                        self.assertEqual(trace, build_trace(families, cap, rate, 1024, seed))
        first = build_trace(families, 8, 80, 1024, 0)
        second = build_trace(families, 8, 80, 1024, 7)
        self.assertNotEqual(first['request_ids'], second['request_ids'])
        # Variant selection is randomized: short-lived families do not all
        # use v1 (the first typo) as their only variant.
        short = build_trace(families, 8, 20, 1024, 0)
        versions = {rid.rsplit(':', 1)[1] for rid in short['request_ids'] if not rid.endswith(':base')}
        self.assertEqual(versions, {'v1', 'v2', 'v3', 'v4', 'v5'})
        damaged = copy.deepcopy(first)
        damaged['batches'][1]['num_reused'] -= 1
        with self.assertRaisesRegex(ValueError, 'quota'):
            validate_trace(damaged, by_id)

    def test_eligibility_and_frozen_hash_failures_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            good = examples(8)
            ineligible = replace(good[0], user_query='Quux zorb?')
            oversized = replace(good[0], retrieved_chunks=['x' * 3000])
            write_examples(root / 'input.jsonl', [ineligible, oversized, good[0]] + good)
            path = build_pool(root / 'input.jsonl', root / 'pool', ChatTokenizer(),
                              num_bases=8, total_requests=8, concurrency_caps=(4,),
                              reuse_percents=(80,))
            manifest, _ = load_pool(path)
            self.assertEqual(manifest['selection']['rejections'],
                             {'synonym_ineligible': 1, 'family_token_limit': 1, 'duplicate_base': 1})
            self.assertEqual(manifest['selection']['scanned_inputs'], 11)
            self.assertEqual(manifest['num_bases'], 8)
            requests = path.parent / 'requests.jsonl'
            requests.write_text(requests.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'has changed'):
                load_pool(path)
            write_examples(root / 'bad.jsonl', [ineligible])
            with self.assertRaisesRegex(ValueError, 'Need 8 eligible families'):
                build_pool(root / 'bad.jsonl', root / 'failed', ChatTokenizer(),
                           num_bases=8, total_requests=8, concurrency_caps=(4,),
                           reuse_percents=(80,))
            self.assertFalse((root / 'failed').exists())


if __name__ == '__main__':
    unittest.main()

