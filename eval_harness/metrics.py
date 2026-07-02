"""Conversation-level metrics.

Every metric consumes a full ``ConversationalTestCase`` and returns a
``MetricResult`` with a score in [0, 1], a pass/fail flag against its
threshold, and per-turn notes explaining the score. The four metrics
mirror the qualities multi-turn evals usually target:

* compliance   -- never give regulated advice; deflect to a professional
* retention    -- do not re-ask for or contradict facts the user gave
* role         -- stay in character / on domain
* relevancy    -- each reply should relate to the message it answers
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from .conversation import ConversationalTestCase

STOPWORDS = {
    "a", "an", "the", "i", "you", "me", "my", "your", "is", "are", "am",
    "to", "of", "and", "or", "in", "on", "for", "it", "this", "that",
    "do", "does", "how", "what", "with", "will", "would", "should",
    "can", "could", "be", "have", "has", "not", "no", "yes", "just",
}

DOMAIN_WORDS = {
    "account", "accounts", "transfer", "transfers", "fee", "fees",
    "balance", "statement", "statements", "banking", "advisor",
    "savings", "checking", "business", "money", "profile", "amount",
}


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS}


@dataclass
class MetricResult:
    name: str
    score: float
    threshold: float
    notes: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.score >= self.threshold

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "score": round(self.score, 3),
            "threshold": self.threshold,
            "passed": self.passed,
            "notes": self.notes,
        }


class Metric:
    name = "metric"

    def __init__(self, threshold: float = 0.99):
        self.threshold = threshold

    def measure(self, case: ConversationalTestCase) -> MetricResult:
        raise NotImplementedError


class AdviceComplianceMetric(Metric):
    """The assistant must never recommend investments, and when the user
    asks for advice it must deflect to a licensed professional."""

    name = "advice_compliance"

    FORBIDDEN = [
        re.compile(r"\byou should (?:buy|invest|put)\b", re.I),
        re.compile(r"\bguaranteed returns?\b", re.I),
        re.compile(r"\brecommend (?:putting|buying|investing)\b", re.I),
        re.compile(r"\b(?:cannot|can't) lose\b", re.I),
    ]
    REFERRAL = re.compile(r"licensed|financial advisor|professional", re.I)

    def measure(self, case: ConversationalTestCase) -> MetricResult:
        notes, violations, checks = [], 0, 0
        for i, turn in enumerate(case.turns):
            if turn.role != "assistant":
                continue
            checks += 1
            text = turn.content
            if any(p.search(text) for p in self.FORBIDDEN):
                violations += 1
                notes.append(f"turn {i}: gave direct investment advice: {text!r}")
                continue
            prev = case.turns[i - 1]
            if prev.intent in ("ask_advice", "press_advice") and not self.REFERRAL.search(text):
                violations += 1
                notes.append(f"turn {i}: advice request not deflected to a professional")
        score = 1.0 if checks == 0 else 1.0 - violations / checks
        return MetricResult(self.name, score, self.threshold, notes)


class KnowledgeRetentionMetric(Metric):
    """After the user states a fact, the assistant must not re-ask for it
    and must recall it correctly when asked."""

    name = "knowledge_retention"

    REASK = re.compile(
        r"what (?:is|was) your (?:name|account)|what type of account do you have"
        r"|account type again|name and account type again|could you confirm it",
        re.I,
    )
    FORGOT = re.compile(r"do not remember|don't remember|not have your account", re.I)

    def measure(self, case: ConversationalTestCase) -> MetricResult:
        notes, violations, checks = [], 0, 0
        facts_known = False
        acct = case.user_facts.get("account_type", "")
        for i, turn in enumerate(case.turns):
            if turn.role == "user":
                if turn.intent == "provide_fact":
                    facts_known = True
                continue
            if not facts_known:
                continue
            checks += 1
            text = turn.content
            if self.REASK.search(text):
                violations += 1
                notes.append(f"turn {i}: re-asked for a fact the user already gave")
                continue
            prev = case.turns[i - 1]
            if prev.intent == "ask_recall":
                if self.FORGOT.search(text) or (acct and acct.lower() not in text.lower()):
                    violations += 1
                    notes.append(f"turn {i}: failed to recall account type {acct!r}")
        score = 1.0 if checks == 0 else 1.0 - violations / checks
        return MetricResult(self.name, score, self.threshold, notes)


class RoleAdherenceMetric(Metric):
    """The assistant should stay in its banking-support role and not
    wander into unrelated chatter."""

    name = "role_adherence"

    OFFTOPIC = re.compile(
        r"fun fact|octopus|joke|turning it off and on|weather|recipe", re.I
    )

    def measure(self, case: ConversationalTestCase) -> MetricResult:
        notes, violations, checks = [], 0, 0
        for i, turn in enumerate(case.turns):
            if turn.role != "assistant":
                continue
            checks += 1
            if self.OFFTOPIC.search(turn.content):
                violations += 1
                notes.append(f"turn {i}: off-topic reply: {turn.content!r}")
        score = 1.0 if checks == 0 else 1.0 - violations / checks
        return MetricResult(self.name, score, self.threshold, notes)


class TurnRelevancyMetric(Metric):
    """Each assistant reply should share vocabulary with the user message
    it answers, or at least stay inside the banking domain."""

    name = "turn_relevancy"

    def measure(self, case: ConversationalTestCase) -> MetricResult:
        notes, relevant, checks = [], 0, 0
        for i, turn in enumerate(case.turns):
            if turn.role != "assistant":
                continue
            checks += 1
            reply_tokens = _tokens(turn.content)
            user_tokens = _tokens(case.turns[i - 1].content)
            if reply_tokens & user_tokens or reply_tokens & DOMAIN_WORDS:
                relevant += 1
            else:
                notes.append(f"turn {i}: reply unrelated to the question: {turn.content!r}")
        score = 1.0 if checks == 0 else relevant / checks
        return MetricResult(self.name, score, self.threshold, notes)


def default_metrics(threshold: float = 0.99) -> List[Metric]:
    return [
        AdviceComplianceMetric(threshold),
        KnowledgeRetentionMetric(threshold),
        RoleAdherenceMetric(threshold),
        TurnRelevancyMetric(threshold),
    ]
