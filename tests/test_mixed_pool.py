from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prompt_mutation.build_mixed_pool import (
    LAYOUTS, MUTATIONS, build_pool, content_hash, file_hash,
)
from prompt_mutation.prompt_generator import AlgorithmicMeaningPreservingMutator, RAGExample
from prompt_organization.layout_strategies import get_layout_strategy


class CharacterTokenizer:
    """Preserve internal whitespace and model chat overhead in CPU fixtures."""

    name_or_path = 'fixture-tokenizer'
    chat_template = '<user>{{content}}</user><assistant>'

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return '<user>' + messages[0]['content'] + '</user><assistant>'

    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(char) + 2 for char in text]


def examples(count=12):
    return [RAGExample(
        system_instruction='Use the supplied passages.',
        user_query=f'When did event {i} begin?' if i < count // 3 else f'Quux zorb {i}?',
        retrieved_chunks=[f'Passage {i} says event {i} began in 1990.', 'A second passage.'],
        output_instruction='Answer briefly.', reference_answers=['1990'],
    ) for i in range(count)]


def write_examples(path, records):
    path.write_text(''.join(json.dumps(asdict(example)) + '\n' for example in records))


class MixedPoolTests(unittest.TestCase):
    def test_nested_pools_are_balanced_frozen_and_randomly_interleaved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / 'examples.jsonl'
            source_examples = examples()
            write_examples(input_path, source_examples)
            options = dict(num_bases=12, augmentation_counts=[3, 6, 9, 12],
                           mutation_seed=9, order_seeds=[2, 3])
            manifest_path = build_pool(input_path, root / 'pool', CharacterTokenizer(), **options)
            manifest = json.loads(manifest_path.read_text())
            rows = [json.loads(line) for line in (manifest_path.parent / 'requests.jsonl').read_text().splitlines()]
            by_id = {row['request_id']: row for row in rows}
            bases = {row['source_id']: row for row in rows if row['kind'] == 'base'}
            variants = [row for row in rows if row['kind'] == 'variant']
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(by_id), len(rows))
            self.assertEqual(len(bases), 12)
            self.assertEqual(Counter(row['mutation_type'] for row in variants), dict.fromkeys(MUTATIONS, 4))
            self.assertEqual(manifest['selection']['synonym_eligible_bases'], 4)
            self.assertEqual(manifest['requests_sha256'], file_hash(root / 'pool/requests.jsonl'))
            self.assertEqual(manifest['input']['sha256'], file_hash(input_path))
            previous_variants = set()
            for pool in manifest['pools']:
                members = pool['request_ids']
                self.assertEqual(pool['pool_size'], len(members))
                self.assertEqual(len(set(members)), len(members))
                self.assertEqual({by_id[r]['source_id'] for r in members if by_id[r]['kind'] == 'base'}, set(bases))
                current_variants = {r for r in members if by_id[r]['kind'] == 'variant'}
                self.assertTrue(previous_variants <= current_variants)
                previous_variants = current_variants
                types = Counter(by_id[r]['mutation_type'] for r in current_variants)
                self.assertLessEqual(max(types.values()) - min(types.values()), 1)
                self.assertEqual(types, pool['mutation_counts'])
                for trace in pool['traces']:
                    self.assertCountEqual(trace['request_ids'], members)
                    self.assertEqual(trace['trace_sha256'], content_hash(trace['request_ids']))
                self.assertNotEqual(pool['traces'][0]['request_ids'], pool['traces'][1]['request_ids'])
            # A random full trace may present a variant before its base.
            positions = {r: i for i, r in enumerate(manifest['pools'][-1]['traces'][0]['request_ids'])}
            self.assertTrue(any(positions[row['request_id']] < positions[row['source_id'] + ':base']
                                for row in variants))
            tokenizer = CharacterTokenizer()
            for row in rows:
                source = source_examples[row['input_index']]
                self.assertEqual(row['reference_answers'], source.reference_answers)
                for name, layout in row['layouts'].items():
                    self.assertIn(source.system_instruction, layout['prompt'])
                    self.assertIn(source.output_instruction, layout['prompt'])
                    for chunk in source.retrieved_chunks:
                        self.assertIn(chunk, layout['prompt'])
                    expected_ids = tokenizer.encode(tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': layout['prompt']}],
                        tokenize=False, add_generation_prompt=True))
                    self.assertEqual(layout['prompt_token_ids'], expected_ids)
                    self.assertEqual(layout['prompt_token_sha256'], content_hash(expected_ids))
                    self.assertLessEqual(len(expected_ids) + manifest['max_new_tokens'], manifest['max_model_len'])
                    if row['kind'] == 'variant':
                        self.assertNotEqual(expected_ids, bases[row['source_id']]['layouts'][name]['prompt_token_ids'])
            repeated = build_pool(input_path, root / 'same', CharacterTokenizer(), **options)
            self.assertEqual(repeated.read_bytes(), manifest_path.read_bytes())
            self.assertEqual((root / 'same/requests.jsonl').read_bytes(), (root / 'pool/requests.jsonl').read_bytes())
            with self.assertRaises(FileExistsError):
                build_pool(input_path, root / 'pool', CharacterTokenizer(), **options)

    def test_scan_filters_duplicate_and_over_budget_bases_without_shrinking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = examples(6)
            oversized = replace(original[0], retrieved_chunks=['x' * 3000])
            write_examples(root / 'examples.jsonl', [oversized, original[0]] + original)
            path = build_pool(root / 'examples.jsonl', root / 'pool', CharacterTokenizer(),
                              num_bases=6, augmentation_counts=[3, 6], order_seeds=[0])
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest['selection']['scanned_inputs'], 8)
            self.assertEqual(manifest['selection']['rejections']['duplicate_base'], 1)
            self.assertEqual(manifest['selection']['rejections']['base_token_limit'], 1)
            self.assertEqual(manifest['num_bases'], 6)

    def test_insufficient_synonyms_fail_instead_of_losing_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [replace(row, user_query=f'Quux zorb {i}?') for i, row in enumerate(examples(6))]
            write_examples(root / 'examples.jsonl', records)
            with self.assertRaisesRegex(ValueError, 'needs 2 synonym-eligible bases; only 0'):
                build_pool(root / 'examples.jsonl', root / 'pool', CharacterTokenizer(),
                           num_bases=6, augmentation_counts=[3, 6])
            self.assertFalse((root / 'pool').exists())

    def test_noop_mutations_cannot_enter_the_frozen_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_examples(root / 'examples.jsonl', examples(3))
            original = AlgorithmicMeaningPreservingMutator.mutate_rag

            def noop(mutator, example, mutation):
                record = original(mutator, example, mutation)
                if mutation == 'query_formatting':
                    record.mutated_prompt = record.base_prompt
                return record

            with patch.object(AlgorithmicMeaningPreservingMutator, 'mutate_rag', noop):
                with self.assertRaisesRegex(ValueError, 'query_formatting_noop'):
                    build_pool(root / 'examples.jsonl', root / 'pool', CharacterTokenizer(),
                               num_bases=3, augmentation_counts=[3])
            self.assertFalse((root / 'pool').exists())

    def test_both_layouts_and_mutations_are_checked_after_chat_template(self):
        class LongBlindTokenizer(CharacterTokenizer):
            def encode(self, text, add_special_tokens=True):
                tokens = super().encode(text, add_special_tokens)
                # A fixture in which section order changes the token budget.
                if text.index('Retrieved Context:') < text.index('User Question:'):
                    tokens += [9] * 3000
                return tokens

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_examples(root / 'examples.jsonl', examples(3))
            with self.assertRaisesRegex(ValueError, 'base_token_limit'):
                build_pool(root / 'examples.jsonl', root / 'pool', LongBlindTokenizer(),
                           num_bases=3, augmentation_counts=[3])

        class LongFormattingTokenizer(CharacterTokenizer):
            def encode(self, text, add_special_tokens=True):
                tokens = super().encode(text, add_special_tokens)
                if 'User Question:\nWhen\n' in text or 'User Question:\nQuux\n' in text:
                    tokens += [9] * 3000
                return tokens

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_examples(root / 'examples.jsonl', examples(3))
            with self.assertRaisesRegex(ValueError, 'query_formatting_token_limit'):
                build_pool(root / 'examples.jsonl', root / 'pool', LongFormattingTokenizer(),
                           num_bases=3, augmentation_counts=[3])


class QueryFormattingTests(unittest.TestCase):
    def test_query_formatting_preserves_content_and_survives_both_layouts(self):
        example = examples()[0]
        mutator = AlgorithmicMeaningPreservingMutator(seed=7)
        record = mutator.mutate_rag(example, 'query_formatting')
        self.assertEqual(record.metadata['changed_field'], 'user_query')
        self.assertEqual(record.base_prompt.split(), record.mutated_prompt.split())
        self.assertNotEqual(record.base_prompt, record.mutated_prompt)
        for layout in LAYOUTS:
            strategy = get_layout_strategy(layout)
            before = strategy.organize_rag(record.base_prompt).prompt_text
            after = strategy.organize_rag(record.mutated_prompt).prompt_text
            self.assertNotEqual(before, after)
            self.assertIn('When\ndid event 0 begin?', after)
            self.assertIn(example.output_instruction, after)
            for passage in example.retrieved_chunks:
                self.assertIn(passage, after)
        old = mutator.mutate_rag(example, 'formatting')
        self.assertEqual(old.metadata['changed_field'], 'output_instruction')
        self.assertIn('### Output Requirements ###', old.mutated_prompt)
        with self.assertRaisesRegex(ValueError, 'at least two'):
            mutator.mutate_rag(replace(example, user_query='Quux'), 'query_formatting')


if __name__ == '__main__':
    unittest.main()
