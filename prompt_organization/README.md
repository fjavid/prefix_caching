
# prompt_organization

This module implements step 4 prompt-organization baselines.

## Goal

Increase the shared prefix between related requests by ordering sections or
normalizing known formatting and chunk-order differences. Measure answer
quality alongside cache benefit: reordering context can change model output.

## Files

- `layout_strategies.py` — layout strategy implementations
- `apply_layouts.py` — CLI to rewrite an existing mutation JSONL using a chosen layout strategy

## Strategies

| Name | Transformation | Uses mutation label |
|---|---|---|
| `original` | No change; baseline | No |
| `stable_first` | Moves the section identified as volatile to the end | Yes |
| `stable_first_blind` | Uses one fixed section order per workload | No |
| `canonicalize` | Normalizes known formatting and sorts chunks/structured fields | No |
| `volatile_last` | Alias of `stable_first`; identical text | Yes |

Enable all four distinct conditions with:

```bash
MODEL_TAG=Llama-3.1-8B-Instruct \
STRATEGIES="original stable_first stable_first_blind canonicalize" \
  ./run_pipeline.sh
```

The default remains `original stable_first`. All strategies consume mutation
JSONLs; they are applied independently to the raw base and mutated prompts,
not composed on an already reorganized output.

### `stable_first_blind`

RAG order: system instruction → output requirements → chunks → query.
Scientific order: equation → output schema → problem → constraints → grid →
parameters. These orders do not change with `mutation_type`. The RAG order
places the query last, so query edits preserve the preceding context; chunk
edits still break reuse within the chunks. Comparing it with `stable_first`
measures the effect of supplying the ground-truth mutation label.

### `canonicalize`

For RAG, collapse whitespace, remove the exact output wrapper introduced by the
formatting mutator, and sort chunks by normalized text. The current schema has
no stable document IDs, so text is the sort key. Preserve duplicate chunks,
case, punctuation, numbers, and the default section order. Typos and synonym
substitutions remain content differences.

For scientific prompts, sort key/value lines in parameters, grid, and constraints
and remove the formatting mutator's output-schema wrapper. Preserve values and
free-text contents. Both new strategies reject section formats they cannot
parse without losing content. This is normalization of this repo's structured
prompt formats, not a general arbitrary-prompt canonicalizer.

When normalization makes a meaning-preserving pair identical,
`metadata.prompt_organization.mutation_collapsed` is `true`. The benchmark
keeps its `partial_reuse` case ID and relation so that it can be compared with
the same source mutation under other layouts; its actual overlap is now 100%.
Analysis reports this collapse rate. Raw no-op mutations and collapsed
meaning-changing pairs remain errors.

Both new strategies have CPU validation. GPU latency and QA effects remain
unmeasured; the 8B run is pending.

### Limitations of `stable_first`

- The volatile section is looked up from the ground-truth
  `mutation_type` (`RAG_VOLATILE_SECTION` / `SCIENTIFIC_VOLATILE_SECTION`). A
  deployed serving system does not know in advance which section a future
  request will change. Interpret this as a policy given extra information,
  not as a deployable policy or a formal performance upper bound.
- **It only reorders whole sections; it never edits content.** So it cannot
  help when the mutation permutes *within* the volatile section. This is why
  `chunk_reorder` remains a difference within the retrieved content. Moving that
  section can preserve preceding boilerplate, but does not recover the chunk
  contents. `canonicalize` addresses that difference by sorting the chunks.
- The numerical findings in `research.md` are historical TinyLlama results
  from before the chat-template fix. Repeat the comparison before using them
  as current evidence.
