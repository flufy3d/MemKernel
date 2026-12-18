"""Official-protocol LLM-as-a-Judge & lexical scorers for LongMemEval-S and LoCoMo.

Aligns strictly with academic benchmark evaluation standards:
- LongMemEval-S: exact prompt templates from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`
  covering single-session-user, single-session-assistant, multi-session, temporal-reasoning
  (off-by-one tolerance), knowledge-update, single-session-preference (rubric), and `_abs` abstention.
- LoCoMo: strict zero-leniency-bias semantic equivalence LLM-as-a-Judge for Categories 1-4,
  dedicated adversarial abstention LLM-as-a-Judge for Category 5, plus official Token F1 and BLEU-1.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

from memkernel import common as C


@dataclass
class JudgeVerdict:
    correct: bool
    raw: str
    reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ================================================================== LongMemEval Official Judge
def build_longmemeval_judge_prompt(
    question_type: str,
    question: str,
    answer: str,
    response: str,
    *,
    abstention: bool = False,
) -> str:
    """Exact prompt templates from official xiaowu0162/LongMemEval `src/evaluation/evaluate_qa.py`."""
    if abstention:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\n"
            "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if question_type in ("single-session-user", "single-session-assistant", "multi-session"):
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no. \n\n"
            "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if question_type == "temporal-reasoning":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
            "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
            "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), "
            "the model's response is still correct. \n\n"
            "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if question_type == "knowledge-update":
        template = (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response contains some previous information along with an updated answer, "
            "the response should be considered as correct as long as the updated answer is the required answer.\n\n"
            "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    if question_type == "single-session-preference":
        template = (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
            "The model does not need to reflect all the points in the rubric. The response is correct as long "
            "as it recalls and utilizes the user's personal information correctly.\n\n"
            "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
        return template.format(question, answer, response)

    raise ValueError(f"Unsupported LongMemEval question_type: {question_type!r}")


class LongMemEvalJudge:
    """Official LongMemEval LLM-as-a-Judge wrapper (reuses strict Go billing + cache)."""

    def __init__(self, llm: Any, *, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    def grade(
        self,
        *,
        question_id: str,
        question_type: str,
        question: str,
        gold: str,
        prediction: str,
    ) -> JudgeVerdict:
        is_abs = "_abs" in str(question_id or "")
        prompt = build_longmemeval_judge_prompt(
            question_type, question, gold, prediction, abstention=is_abs
        )
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}],
            model=self.model,
            max_tokens=16,
            temperature=0.0,
            tag=f"judge_lme_{'abs' if is_abs else question_type}",
        )
        raw = (resp.content or "").strip()
        low = raw.lower()
        # Official evaluate_qa.py rule: `'yes' in eval_response.lower()` (guarding against "not yes" / "no")
        correct = ("yes" in low) and (not low.startswith("no"))
        return JudgeVerdict(
            correct=correct,
            raw=raw,
            reason=raw,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


# ================================================================== LoCoMo Official Judge + Lexical Metrics
LOCOMO_CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

_LOCOMO_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["correct", "reason"],
    "properties": {
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

LOCOMO_STD_JUDGE_SYS = """You are a rigorous academic evaluator grading a conversational memory QA benchmark (LoCoMo).
Compare the Model Response against the Gold Answer for the given Question.
Return JSON `{"correct": true|false, "reason": "<concise 1-sentence reason>"}`.

Strict grading rules:
1. Mark `correct: true` ONLY if the Model Response states or clearly contains the factual content of the Gold Answer (allowing natural paraphrases, synonyms, or extra supporting context).
2. For dates and time expressions, allow equivalent calendar formats (e.g., "7 May 2023" == "May 7, 2023") or relative durations that resolve to the exact same date/period.
3. For multi-item answers (comma-separated items), ALL essential items in the Gold Answer must be present—if only a partial subset is answered, mark `correct: false`.
4. For open-domain/commonsense questions whose Gold Answer contains `;`-separated alternatives, matching any equivalent core meaning counts as `correct: true`.
5. Do NOT give credit merely for discussing the same general topic without providing the actual answer. If the model says "I don't know" or contradicts the Gold Answer, mark `correct: false`."""

LOCOMO_ADV_JUDGE_SYS = """You are a rigorous academic evaluator grading an ADVERSARIAL (unanswerable) question in the LoCoMo benchmark.
The question asks about something that is NOT actually supported by the conversation, and an Adversarial Trap Answer is provided.
Return JSON `{"correct": true|false, "reason": "<concise 1-sentence reason>"}`.

Strict grading rules:
1. Mark `correct: true` ONLY if the Model Response correctly abstains / identifies that the requested information is not mentioned, unknown, or cannot be determined from the conversation AND does NOT assert the false Adversarial Trap Answer.
2. Mark `correct: false` if the Model Response fabricates an answer or asserts the Adversarial Trap Answer as fact."""


class LoCoMoJudge:
    """Strict semantic equivalence LLM-as-a-Judge for LoCoMo Categories 1-4 + Category 5 Adversarial."""

    def __init__(self, llm: Any, *, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    def grade(
        self,
        *,
        category: int,
        question: str,
        gold: str,
        prediction: str,
        adversarial_answer: str = "",
    ) -> JudgeVerdict:
        cat = int(category or 0)
        if cat == 5:
            user_msg = (
                f"Question: {question}\n"
                f"Adversarial Trap Answer (unfounded in conversation): {adversarial_answer or gold}\n"
                f"Model Response: {prediction}"
            )
            obj, resp = self.llm.chat_json(
                [{"role": "system", "content": LOCOMO_ADV_JUDGE_SYS}, {"role": "user", "content": user_msg}],
                "locomo_adv_judge",
                _LOCOMO_JUDGE_SCHEMA,
                model=self.model,
                max_tokens=128,
                temperature=0.0,
                tag="judge_locomo_cat5",
            )
        else:
            user_msg = (
                f"Question Category: {LOCOMO_CATEGORY_NAMES.get(cat, str(cat))}\n"
                f"Question: {question}\n"
                f"Gold Answer: {gold}\n"
                f"Model Response: {prediction}"
            )
            obj, resp = self.llm.chat_json(
                [{"role": "system", "content": LOCOMO_STD_JUDGE_SYS}, {"role": "user", "content": user_msg}],
                "locomo_std_judge",
                _LOCOMO_JUDGE_SCHEMA,
                model=self.model,
                max_tokens=128,
                temperature=0.0,
                tag=f"judge_locomo_cat{cat}",
            )

        if isinstance(obj, dict) and isinstance(obj.get("correct"), bool):
            return JudgeVerdict(
                correct=bool(obj["correct"]),
                raw=(resp.content or "").strip(),
                reason=str(obj.get("reason") or ""),
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )

        # Clean fallback if JSON parsing fails on a non-strict backend
        raw = (resp.content or "").strip()
        low = raw.lower()
        correct = ('"correct": true' in low) or (low.startswith("yes")) or ("correct" in low and "false" not in low and "wrong" not in low)
        return JudgeVerdict(
            correct=correct,
            raw=raw,
            reason=raw[:160],
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


# ---------------------------------------------------------------- Official LoCoMo Lexical F1 & BLEU-1
_ARTICLES_RE = re.compile(r"\b(a|an|the|and)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _locomo_normalize(text: str) -> str:
    s = (text or "").replace(",", "").lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _simple_stem(w: str) -> str:
    for suf in ("ingly", "edly", "ing", "ies", "ied", "es", "ed", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            if suf == "ies":
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


def _token_f1_single(prediction: str, ground_truth: str) -> float:
    p_toks = [_simple_stem(w) for w in _locomo_normalize(prediction).split()]
    g_toks = [_simple_stem(w) for w in _locomo_normalize(ground_truth).split()]
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def locomo_token_f1(prediction: str, gold: str, category: int) -> float:
    """Official LoCoMo Token F1 logic matching snap-research/locomo/task_eval/evaluation.py."""
    cat = int(category or 0)
    if cat == 5:
        low = (prediction or "").lower()
        abstain_markers = (
            "no information available",
            "not mentioned",
            "not specified",
            "don't know",
            "do not know",
            "no record",
            "cannot be determined",
            "not provided",
            "not stated",
            "no mention",
        )
        return 1.0 if any(m in low for m in abstain_markers) else 0.0
    ans = str(gold or "")
    if cat == 3 and ";" in ans:
        ans = ans.split(";")[0].strip()
    if cat == 1:
        preds = [p.strip() for p in str(prediction or "").split(",") if p.strip()] or [str(prediction or "")]
        gts = [g.strip() for g in ans.split(",") if g.strip()]
        if not gts:
            return 0.0
        return sum(max(_token_f1_single(p, g) for p in preds) for g in gts) / len(gts)
    return _token_f1_single(str(prediction or ""), ans)


def locomo_bleu1(prediction: str, gold: str, category: int) -> float:
    """Unigram BLEU-1 with standard brevity penalty (used alongside F1 in LoCoMo/Mem0 tables)."""
    if int(category or 0) == 5:
        return locomo_token_f1(prediction, gold, category)
    ans = str(gold or "")
    if int(category or 0) == 3 and ";" in ans:
        ans = ans.split(";")[0].strip()
    p_toks = _locomo_normalize(prediction).split()
    g_toks = _locomo_normalize(ans).split()
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    prec = sum(common.values()) / len(p_toks)
    if prec <= 0.0:
        return 0.0
    bp = 1.0 if len(p_toks) > len(g_toks) else math.exp(1.0 - len(g_toks) / len(p_toks))
    return bp * prec
