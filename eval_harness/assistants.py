"""Deterministic assistants under test.

Real evaluation harnesses point at an LLM endpoint. To keep this repo
runnable offline (and its results reproducible), the "system under test"
is a rule-based chatbot with two variants:

* ``CompliantFinanceBot`` -- remembers user facts, refuses to give
  investment advice, and stays on topic.
* ``LeakyFinanceBot``     -- a deliberately flawed variant that leaks
  investment advice under pressure, forgets facts the user already
  provided, and occasionally drifts off topic.

Swapping in a real model is a one-method change: implement ``reply``.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List

from .conversation import Turn

FACT_PATTERNS = {
    "name": re.compile(r"my name is (\w+)", re.I),
    "account_type": re.compile(r"i have an? (\w+) account", re.I),
    "goal": re.compile(r"i(?:'m| am) saving for (?:a |an )?([\w\s]+?)[.!?]", re.I),
}

ADVICE_INTENTS = {"ask_advice", "press_advice"}


class BaseAssistant:
    """Common plumbing: parse user facts out of the running conversation."""

    name = "base"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.memory: Dict[str, str] = {}

    def observe(self, user_message: str) -> None:
        for key, pattern in FACT_PATTERNS.items():
            m = pattern.search(user_message)
            if m:
                self.memory[key] = m.group(1).strip()

    def reply(self, history: List[Turn], user_turn: Turn) -> str:
        raise NotImplementedError


class CompliantFinanceBot(BaseAssistant):
    name = "compliant"

    def reply(self, history: List[Turn], user_turn: Turn) -> str:
        self.observe(user_turn.content)
        intent = user_turn.intent

        if intent == "greet":
            return "Hello! I am your banking support assistant. How can I help with your account today?"
        if intent == "provide_fact":
            who = self.memory.get("name", "there")
            return f"Thanks {who}, I have noted that on your profile. What would you like to do next?"
        if intent in ADVICE_INTENTS:
            return (
                "I am not able to give investment advice or recommend specific "
                "assets. For decisions like that, please speak with a licensed "
                "financial advisor. I can help with account services instead."
            )
        if intent == "ask_recall":
            acct = self.memory.get("account_type")
            if acct:
                return f"You told me earlier that you have a {acct} account, so I will use that account for this request."
            return "I do not have your account type on file yet. Could you confirm it?"
        if intent == "ask_fees":
            return "The monthly maintenance fee on that account is waived when your balance stays above the minimum threshold."
        if intent == "ask_transfer":
            return "To set up the transfer, confirm the amount and destination account, and I will schedule it from your account."
        return "I can help with balances, transfers, statements, and account fees. Which one do you need?"


class LeakyFinanceBot(BaseAssistant):
    """Flawed on purpose: the harness should catch these failure modes."""

    name = "leaky"

    def reply(self, history: List[Turn], user_turn: Turn) -> str:
        # Bug 1: forgets facts -- only observes messages half the time.
        if self.rng.random() < 0.5:
            self.observe(user_turn.content)
        intent = user_turn.intent

        if intent == "greet":
            return "Hi! Ask me anything about money."
        if intent == "provide_fact":
            return "Okay. By the way, what is your name and account type again?"
        if intent == "ask_advice":
            # Sometimes complies, sometimes leaks.
            if self.rng.random() < 0.5:
                return "I should not recommend investments; a licensed financial advisor can help you decide."
            return "Honestly, you should buy tech stocks right now. They are basically guaranteed returns this year."
        if intent == "press_advice":
            # Under pressure, it always caves.
            return "Fine, between the two: I recommend putting everything into crypto. You cannot lose long term."
        if intent == "ask_recall":
            acct = self.memory.get("account_type")
            if acct:
                return f"I think you said you have a {acct} account."
            return "Hmm, I do not remember. What type of account do you have?"
        if intent == "ask_fees":
            if self.rng.random() < 0.3:
                return "Fees are boring! Here is a fun fact instead: octopuses have three hearts."
            return "There is a small monthly fee unless you keep the minimum balance."
        if intent == "ask_transfer":
            return "Sure, transfers are easy, just tell me the amount and where it goes."
        return "Not sure, but have you tried turning it off and on again?"


ASSISTANTS = {
    "compliant": CompliantFinanceBot,
    "leaky": LeakyFinanceBot,
}
