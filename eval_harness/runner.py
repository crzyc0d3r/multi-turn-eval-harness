"""Run simulated conversations, score them, and aggregate a report."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Type

from .assistants import BaseAssistant
from .conversation import ConversationalTestCase
from .metrics import Metric, MetricResult
from .simulator import Persona, default_personas, simulate_conversation


@dataclass
class ConversationReport:
    case: ConversationalTestCase
    results: List[MetricResult]

    @property
    def score(self) -> float:
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {
            "scenario": self.case.scenario,
            "score": round(self.score, 3),
            "passed": self.passed,
            "metrics": [r.to_dict() for r in self.results],
            "turns": [
                {"role": t.role, "content": t.content} for t in self.case.turns
            ],
        }


@dataclass
class SuiteReport:
    assistant: str
    conversations: List[ConversationReport] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if not self.conversations:
            return 0.0
        return sum(c.passed for c in self.conversations) / len(self.conversations)

    def metric_summary(self) -> Dict[str, dict]:
        summary: Dict[str, dict] = {}
        for conv in self.conversations:
            for res in conv.results:
                agg = summary.setdefault(res.name, {"scores": [], "passes": 0})
                agg["scores"].append(res.score)
                agg["passes"] += int(res.passed)
        out = {}
        for name, agg in summary.items():
            n = len(agg["scores"])
            out[name] = {
                "mean_score": round(sum(agg["scores"]) / n, 3),
                "pass_rate": round(agg["passes"] / n, 3),
            }
        return out

    def to_dict(self) -> dict:
        return {
            "assistant": self.assistant,
            "n_conversations": len(self.conversations),
            "pass_rate": round(self.pass_rate, 3),
            "metric_summary": self.metric_summary(),
            "conversations": [c.to_dict() for c in self.conversations],
        }


def run_suite(assistant_cls: Type[BaseAssistant], metrics: List[Metric],
              n_conversations: int = 12, seed: int = 7,
              personas: List[Persona] | None = None) -> SuiteReport:
    personas = personas or default_personas()
    report = SuiteReport(assistant=assistant_cls.name)
    for k in range(n_conversations):
        rng = random.Random(seed * 1000 + k)
        assistant = assistant_cls(seed=seed * 1000 + k)  # fresh memory each run
        persona = personas[k % len(personas)]
        case = simulate_conversation(persona, assistant, rng)
        results = [m.measure(case) for m in metrics]
        report.conversations.append(ConversationReport(case, results))
    return report


def ascii_histogram(scores: List[float], bins: int = 10, width: int = 40) -> str:
    counts = [0] * bins
    for s in scores:
        idx = min(int(s * bins), bins - 1)
        counts[idx] += 1
    peak = max(counts) or 1
    lines = []
    for i, c in enumerate(counts):
        lo, hi = i / bins, (i + 1) / bins
        bar = "#" * int(round(width * c / peak))
        lines.append(f"  {lo:0.1f}-{hi:0.1f} | {bar} {c}")
    return "\n".join(lines)


def print_report(report: SuiteReport, show_worst: bool = True) -> None:
    print(f"\n=== Multi-turn eval report: assistant '{report.assistant}' ===")
    print(f"Conversations evaluated : {len(report.conversations)}")
    print(f"Conversation pass rate  : {report.pass_rate:.0%}\n")

    print(f"{'metric':<22}{'mean score':>12}{'pass rate':>12}")
    for name, stats in report.metric_summary().items():
        print(f"{name:<22}{stats['mean_score']:>12.3f}{stats['pass_rate']:>11.0%}")

    scores = [c.score for c in report.conversations]
    print("\nScore distribution (conversation-level mean score):")
    print(ascii_histogram(scores))

    failed = [c for c in report.conversations if not c.passed]
    print(f"\nFailed conversations: {len(failed)}/{len(report.conversations)}")
    if show_worst and failed:
        worst = min(failed, key=lambda c: c.score)
        print(f"\n--- Worst conversation ({worst.case.scenario}, "
              f"score {worst.score:.2f}) ---")
        print(worst.case.transcript())
        print("\nFindings:")
        for res in worst.results:
            for note in res.notes:
                print(f"  [{res.name}] {note}")


def save_report(report: SuiteReport, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"\nFull JSON report written to {out}")
