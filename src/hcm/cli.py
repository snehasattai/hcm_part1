"""Interactive / scripted CLI.

    python -m hcm.cli chat                     # REPL
    python -m hcm.cli demo                     # scripted multi-turn walkthrough
    python -m hcm.cli ask "maternity leave?"   # one shot
"""
from __future__ import annotations

import sys

import time

from .graph.build import Engine

DEMO = [
    "hi",
    "how many leave days do I have left?",
    "what is our maternity leave policy?",
    "and for a third child?",
    "apply for 3 days leave starting 15 September",
    "yes",
    "why was my May payslip lower than usual?",
]


def _run(engine: Engine, session: str, text: str, show_trace: bool = True) -> None:
    state, tracer = engine.turn(session, text)
    print(f"\n\033[1m> {text}\033[0m")
    print(state.answer)
    if state.citations:
        print(f"  citations: {', '.join(state.citations)}")
    if show_trace:
        print("\033[2m" + tracer.render() + "\033[0m")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "chat"
    engine = Engine()
    if cmd == "demo":
        session = f"demo-{int(time.time())}"  # fresh session so the walkthrough is repeatable
        for line in DEMO:
            _run(engine, session, line)
        return
    if cmd == "ask":
        _run(engine, "oneshot", " ".join(sys.argv[2:]))
        return
    session = "cli"
    print("Darwinbox HCM agent. Ctrl-C to exit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text:
            _run(engine, session, text)


if __name__ == "__main__":
    main()
