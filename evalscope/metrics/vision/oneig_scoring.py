# Copyright (c) Alibaba, Inc. and its affiliates.
"""Pure scoring functions for OneIG-Bench (SJTU/StepFun, arXiv:2506.07977).

Mirrors the official evaluator scripts:

- Alignment (``scripts/alignment/alignment_score.py``): every atomic question is answered
  by a VLM judge; the answer scores 1.0 only when it is exactly ``'Yes'`` (capitalized,
  the official template asks for ``'Yes' or 'No' only``). A question whose parent is
  adjusted to 0 is forced to 0. The per-prompt score is the mean of adjusted scores and
  the official overall score is the mean of per-prompt scores.
- Text (``scripts/text/text_score.py``): the image text is transcribed and compared with
  the ground-truth fragments after ``preprocess_string`` cleaning (legal characters only;
  Chinese drops all whitespace, English collapses whitespace; case is preserved). Three
  quantities are computed over all fragments: the mean Levenshtein edit distance (ED),
  the completion ratio (fragments with ED == 0 over all fragments, CR) and the word
  accuracy (matched tokens over ground-truth tokens, WAC). The official composite is
  ``1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED`` with MAX_ED 100 (English) and
  50 (Chinese).
"""

import re

ALIGNMENT_ACCEPT = 'Yes'
"""The official alignment judge replies 'Yes' or 'No' and the matcher compares exactly."""

TEXT_MAX_EDIT_DISTANCE = {'en': 100.0, 'zh': 50.0}


def detect_language_safe(text: str) -> str:
    """Language for the Text composite: zh when the text contains CJK, else en."""
    return 'zh' if re.search(r'[一-龥]', text or '') else 'en'


def alignment_counts(questions: list, answers: dict) -> tuple:
    """Official alignment score for one prompt: ``(score, yes_sum, question_count)``.

    ``questions`` is the normalized question list (qid/question/dependency) and
    ``answers`` maps qid -> judge reply. Mirrors the official flow: exact 'Yes' match,
    then dependency propagation, then the mean over all questions.
    """
    total = len(questions)
    if not total:
        return 0.0, 0, 0
    raw = {q['qid']: float(answers.get(q['qid'], '') == ALIGNMENT_ACCEPT) for q in questions}
    adjusted = dict(raw)
    for q in questions:
        if any(adjusted.get(pid, 1.0) == 0.0 for pid in q['dependency']):
            adjusted[q['qid']] = 0.0
    yes_sum = sum(adjusted.values())
    return yes_sum / total, yes_sum, total


# Same legal-character whitelist as the official preprocess_string.
_LEGAL_CHARS = re.compile(r'[一-龥a-zA-Z0-9\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ]')
_HALLUCINATION_KEYWORDS = ('addCriterion', 'No text recognized.', 'No text recognized')


def preprocess_string(text: str) -> str:
    """Official cleaning: keep legal characters; Chinese drops all whitespace, English
    collapses whitespace. Case is preserved (the official matcher is case-sensitive)."""
    cleaned = ''.join(_LEGAL_CHARS.findall(text or ''))
    if re.search(r'[一-龥]', cleaned):
        return ''.join(cleaned.split())
    return re.sub(r'\s+', ' ', cleaned).strip()


def clean_ocr_hallucinations(text: str) -> str:
    """Remove the official hallucination keywords from an OCR reply."""
    result = text or ''
    for keyword in _HALLUCINATION_KEYWORDS:
        result = result.replace(f'\n{keyword}', '').replace(f'{keyword}\n', '').replace(keyword, '')
    return result


def levenshtein(a: str, b: str) -> int:
    """Plain Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def text_counts(gt_fragments: list, ocr_text: str, max_edit_distance: float) -> dict:
    """Official Text quantities for one image.

    The official evaluator preprocesses the whole ground truth (the text_content cell,
    whose fragments become one merged string once the repr punctuation is stripped) and
    compares every per-subimage OCR reply against it. With one generated image per
    prompt there is a single OCR reply, so the counts are one pair:
    ``{'ed': (distance, 1), 'cr': (match, 1), 'wac': (matched_tokens, gt_tokens),
    'max_edit_distance': MAX_ED}``.
    """
    from collections import Counter

    merged_gt = ' '.join(str(fragment) for fragment in gt_fragments)
    gt_text = preprocess_string(merged_gt)
    ocr_text = preprocess_string(clean_ocr_hallucinations(ocr_text))
    if re.search(r'[一-龥]', gt_text):
        gt_tokens = list(gt_text)
        ocr_tokens = list(ocr_text)
    else:
        gt_tokens = gt_text.split()
        ocr_tokens = ocr_text.split()
    distance = levenshtein(gt_text, ocr_text)
    completion = 1.0 if distance == 0 else 0.0
    gt_counter = Counter(gt_tokens)
    ocr_counter = Counter(ocr_tokens)
    matched = sum((gt_counter & ocr_counter).values())
    return {
        'ed': (distance, 1),
        'cr': (completion, 1),
        'wac': (matched, len(gt_tokens)),
        'max_edit_distance': max_edit_distance,
    }


def text_composite_score(ed_mean: float, cr: float, wac: float, max_edit_distance: float) -> float:
    """Official composite: ``1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED``."""
    penalty = min(max_edit_distance, ed_mean) * (1 - cr) * (1 - wac) / max_edit_distance
    return 1 - penalty
