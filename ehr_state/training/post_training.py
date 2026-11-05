"""Run supervised post-training and its evaluation workflows."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module

COMMANDS = {
    "train": ("supervised", "Train on supervised patient histories."),
    "evaluate": ("frozen_evaluate", "Evaluate a frozen encoder on prepared downstream tasks."),
    "validation": ("validation", "Prepare a validation cohort or evaluate a saved checkpoint."),
    "merge-labs": ("verify_lab_evaluation", "Verify and merge laboratory evaluation shards."),
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="\n".join(f"  {name:<20} {help_text}" for name, (_, help_text) in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(args[:1]).command
    module, _ = COMMANDS[command]
    entry = import_module(f"ehr_state.training._runtime.{module}")
    return entry.main(args[1:]) or 0


if __name__ == "__main__":
    raise SystemExit(main())
