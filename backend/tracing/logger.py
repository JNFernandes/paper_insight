import time
from typing import Optional


def make_trace(
    agent:      str,
    status:     str,
    start_time: float,
    error:      Optional[str] = None,
    tokens:     Optional[int] = None,
    metadata:   Optional[dict] = None,
) -> dict:
    return {
        "agent":       agent,
        "status":      status,
        "duration_ms": int((time.time() - start_time) * 1000),
        "error":       error,
        "tokens":      tokens,
        "metadata":    metadata or {},
    }


def print_traces(traces: list[dict]) -> None:
    print("\n=== Pipeline trace ===")
    total_ms     = sum(t["duration_ms"] for t in traces)
    total_tokens = sum(t.get("tokens") or 0 for t in traces)
    for t in traces:
        icon = "+" if t["status"] == "ok" else "!"
        tok  = f"  {t['tokens']}t" if t.get("tokens") else ""
        err  = f"  ERROR: {t['error']}" if t.get("error") else ""
        print(f"  [{icon}] {t['agent']:<28} {t['duration_ms']:>5}ms{tok}{err}")
    print(f"  {'─'*50}")
    print(f"  total   {total_ms:>8}ms")
    print(f"  tokens  {total_tokens:>8}")
    print()