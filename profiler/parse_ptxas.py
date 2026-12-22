#!/usr/bin/env python3
"""Parse nvcc --ptxas-options=-v output into structured JSON."""
import argparse
import json
import re
import sys
from pathlib import Path

KERNEL_RE = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
USED_RE = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s+(\d+)\s+bytes\s+smem)?(?:,\s+(\d+)\s+bytes\s+cmem\[0\])?"
)
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")

def parse_ptxas_log(text: str) -> list[dict]:
    records = []
    current = None
    for line in text.splitlines():
        m_k = KERNEL_RE.search(line)
        if m_k:
            if current:
                records.append(current)
            current = {
                "symbol": m_k.group(1),
                "arch": m_k.group(2),
                "registers_per_thread": 0,
                "shared_mem_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
            }
            continue
        if not current:
            continue
        m_s = SPILL_RE.search(line)
        if m_s:
            current["spill_stores_bytes"] = int(m_s.group(1))
            current["spill_loads_bytes"] = int(m_s.group(2))
        m_u = USED_RE.search(line)
        if m_u:
            current["registers_per_thread"] = int(m_u.group(1))
            if m_u.group(2):
                current["shared_mem_bytes"] = int(m_u.group(2))
    if current:
        records.append(current)
    return records

def main():
    parser = argparse.ArgumentParser(description="Parse ptxas verbose compiler logs.")
    parser.add_argument("log_file", nargs="?", help="Path to build log (or stdin)")
    parser.add_argument("--out", help="Output JSON path")
    args = parser.parse_args()

    raw = Path(args.log_file).read_text(encoding="utf-8") if args.log_file else sys.stdin.read()
    parsed = parse_ptxas_log(raw)
    payload = json.dumps(parsed, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    else:
        print(payload)

if __name__ == "__main__":
    main()
