"""Reference-based QA scores. No model, GPU, or external API is used."""

from collections import Counter
import re
import string
from typing import Any, Dict, List, Optional


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: case, ASCII punctuation, articles, whitespace."""
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    return 2.0 * common / (len(predicted) + len(expected))


def score_answer(text: str, references: Optional[List[str]]) -> Dict[str, Any]:
    """Score the complete answer against the best matching reference alias.

    Missing references are unscored, not incorrect. Empty generations score
    zero against an available nonempty reference, even if normalization strips
    that reference down to an empty string (e.g. the literal answer "A").
    """
    references = [answer for answer in (references or []) if answer.strip()]
    empty = not text.strip()
    return {
        'reference_available': bool(references),
        'empty_output': empty,
        'exact_match': (
            float(not empty and any(normalize_answer(text) == normalize_answer(answer)
                                    for answer in references))
            if references else None
        ),
        'token_f1': (
            max(token_f1(text, answer) for answer in references) if references and not empty
            else (0.0 if references else None)
        ),
    }


def score_case_outputs(case: Dict[str, Any], base_text: str,
                       followup_text: str) -> Dict[str, Dict[str, Any]]:
    metadata = case.get('metadata') or {}
    # The old single reference_answers field cannot identify an unrelated or
    # meaning-changing followup's answer. Only use the per-request fields.
    is_qa = case.get('workload') == 'rag'
    return {
        'base': score_answer(base_text, metadata.get('base_reference_answers') if is_qa else None),
        'followup': score_answer(followup_text, metadata.get('followup_reference_answers') if is_qa else None),
    }
