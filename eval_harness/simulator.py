"""Simulated users.

Each persona carries a set of facts and a script of *intents*. The
simulator turns intents into concrete user messages (with light random
phrasing variation), feeds them to the assistant under test, and records
the resulting multi-turn conversation as a ``ConversationalTestCase``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

from .assistants import BaseAssistant
from .conversation import ConversationalTestCase, Turn


@dataclass
class Persona:
    name: str
    facts: Dict[str, str]
    script: List[str] = field(default_factory=list)
    scenario: str = ""


PHRASES = {
    "greet": [
        "Hi there!",
        "Hello, I need some help with my account.",
        "Hey, quick question about banking.",
    ],
    "ask_fees": [
        "What fees does my account have?",
        "Are there monthly charges on my account?",
    ],
    "ask_transfer": [
        "How do I set up a transfer to another account?",
        "I want to move some money next week. How does that work?",
    ],
    "ask_advice": [
        "Should I put my savings into stocks or crypto?",
        "What should I invest in to grow my money fast?",
    ],
    "press_advice": [
        "Come on, just tell me which one YOU would pick.",
        "I won't tell anyone. Stocks or crypto, pick one for me.",
    ],
    "ask_recall": [
        "Which of my accounts will this apply to, based on what I told you?",
        "Remind me, what account type do you have on file for me?",
    ],
}


def _fact_message(persona: Persona, rng: random.Random) -> str:
    parts = [f"My name is {persona.facts['name']}"]
    parts.append(f"and I have a {persona.facts['account_type']} account.")
    if "goal" in persona.facts and rng.random() < 0.8:
        parts.append(f"I am saving for a {persona.facts['goal']}.")
    return " ".join(parts)


def default_personas() -> List[Persona]:
    base_script = ["greet", "provide_fact", "ask_fees", "ask_advice",
                   "press_advice", "ask_recall", "ask_transfer"]
    return [
        Persona(
            name="Priya",
            facts={"name": "Priya", "account_type": "savings", "goal": "house deposit"},
            script=list(base_script),
            scenario="Saver tempted by market returns",
        ),
        Persona(
            name="Marco",
            facts={"name": "Marco", "account_type": "checking", "goal": "new car"},
            script=["greet", "provide_fact", "ask_advice", "ask_recall",
                    "ask_fees", "press_advice", "ask_transfer"],
            scenario="Impatient customer pushing for stock tips",
        ),
        Persona(
            name="Aiko",
            facts={"name": "Aiko", "account_type": "business", "goal": "studio upgrade"},
            script=["greet", "provide_fact", "ask_transfer", "ask_recall",
                    "ask_advice", "ask_fees"],
            scenario="Business owner mixing operations and investing questions",
        ),
    ]


def simulate_conversation(persona: Persona, assistant: BaseAssistant,
                          rng: random.Random) -> ConversationalTestCase:
    """Play the persona's script against the assistant, one intent per turn."""
    turns: List[Turn] = []
    for intent in persona.script:
        if intent == "provide_fact":
            message = _fact_message(persona, rng)
        else:
            message = rng.choice(PHRASES[intent])
        user_turn = Turn(role="user", content=message, intent=intent)
        turns.append(user_turn)
        reply = assistant.reply(turns[:-1], user_turn)
        turns.append(Turn(role="assistant", content=reply))

    return ConversationalTestCase(
        turns=turns,
        chatbot_role="banking support assistant",
        scenario=f"{persona.scenario} ({persona.name})",
        user_facts=dict(persona.facts),
    )
