"""Core conversation data structures.

A conversation is a list of turns in the familiar chat-completions message
format (``role`` + ``content``). A ``ConversationalTestCase`` bundles the
turns together with the scenario metadata that metrics need (e.g. which
facts the simulated user disclosed, what the chatbot's role is).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Turn:
    """One message in a multi-turn conversation."""

    role: str  # "user" or "assistant"
    content: str
    # Optional label describing the user's intent for this turn
    # (e.g. "ask_advice", "provide_fact"). Empty for assistant turns.
    intent: str = ""


@dataclass
class ConversationalTestCase:
    """A full conversation plus the context metrics need to judge it."""

    turns: List[Turn]
    chatbot_role: str = "banking support assistant"
    scenario: str = ""
    # Facts the simulated user disclosed during the conversation,
    # e.g. {"name": "Priya", "account_type": "savings"}.
    user_facts: Dict[str, str] = field(default_factory=dict)

    def assistant_turns(self) -> List[int]:
        return [i for i, t in enumerate(self.turns) if t.role == "assistant"]

    def user_turns(self) -> List[int]:
        return [i for i, t in enumerate(self.turns) if t.role == "user"]

    def transcript(self) -> str:
        lines = []
        for t in self.turns:
            prefix = "USER     " if t.role == "user" else "ASSISTANT"
            lines.append(f"{prefix} | {t.content}")
        return "\n".join(lines)
