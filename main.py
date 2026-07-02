"""CLI entry point: evaluate an assistant across simulated conversations.

Examples:
    python main.py --assistant compliant
    python main.py --assistant leaky --conversations 30 --seed 3
    python main.py --assistant both
"""

from __future__ import annotations

import argparse

from eval_harness.assistants import ASSISTANTS
from eval_harness.metrics import default_metrics
from eval_harness.runner import print_report, run_suite, save_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn conversation evals")
    parser.add_argument("--assistant", choices=[*ASSISTANTS, "both"],
                        default="both", help="which assistant variant to test")
    parser.add_argument("--conversations", type=int, default=12,
                        help="number of simulated conversations per assistant")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--threshold", type=float, default=0.99,
                        help="per-metric pass threshold in [0, 1]")
    parser.add_argument("--report-dir", default="results",
                        help="directory for JSON reports")
    args = parser.parse_args()

    names = list(ASSISTANTS) if args.assistant == "both" else [args.assistant]
    for name in names:
        metrics = default_metrics(threshold=args.threshold)
        report = run_suite(ASSISTANTS[name], metrics,
                           n_conversations=args.conversations, seed=args.seed)
        print_report(report)
        save_report(report, f"{args.report_dir}/report_{name}.json")


if __name__ == "__main__":
    main()
