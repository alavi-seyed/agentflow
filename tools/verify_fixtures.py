"""Verify every invalid fixture against the code recorded in EXPECTED.md.

Static cases (lexical, syntax, semantic, E-DOM-01..04) must be rejected by
`--check`. Runtime cases (E-RUN-*, E-DOM-05..07) must pass `--check` but must
produce their code under `--run`.

Run:  python tools/verify_fixtures.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "invalid"
EXPECTED = FIXTURES / "EXPECTED.md"

ROW = re.compile(r"^\|\s*`([^`]+\.awf)`\s*\|\s*`(E-[A-Z]+-\d+)`")

RUNTIME_CODES = {"E-RUN-01", "E-RUN-02", "E-RUN-03", "E-RUN-04",
                 "E-DOM-05", "E-DOM-06", "E-DOM-07"}


def parse_expected() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in EXPECTED.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line.strip())
        if m:
            rows.append((m.group(1), m.group(2)))
    return rows


def run_cli(mode: str, path: Path) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "agentflow.cli", mode, str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    found = re.findall(r"E-[A-Z]+-\d+", out)
    return proc.returncode, (found[0] if found else "")


def main() -> int:
    rows = parse_expected()
    if not rows:
        print("no rows parsed from EXPECTED.md")
        return 1

    failures = 0
    print(f"{'fixture':<40} {'expected':<11} {'mode':<7} {'actual':<11} result")
    print("-" * 88)

    for name, expected in rows:
        path = FIXTURES / name
        if not path.exists():
            print(f"{name:<40} {expected:<11} {'-':<7} {'MISSING':<11} FAIL")
            failures += 1
            continue

        if expected in RUNTIME_CODES:
            code, actual = run_cli("--run", path)
            static_code, _ = run_cli("--check", path)
            ok = actual == expected and code == 4 and static_code == 0
            mode = "--run"
        else:
            code, actual = run_cli("--check", path)
            ok = actual == expected and code != 0
            mode = "--check"

        print(f"{name:<40} {expected:<11} {mode:<7} {actual or '-':<11} {'ok' if ok else 'FAIL'}")
        if not ok:
            failures += 1

    print("-" * 88)
    print(f"{len(rows) - failures}/{len(rows)} fixtures behave exactly as documented")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
