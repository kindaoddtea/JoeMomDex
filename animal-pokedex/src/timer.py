"""
Lightweight timing utility for the Pokédex pipeline.
Usage:
    from src.timer import T
    with T("label"):
        do_something()
"""
import time
from contextlib import contextmanager

# Indentation level so nested timers print nicely
_depth = 0
_PREFIX = "  "
_COL = 60   # column where the time is right-aligned


@contextmanager
def T(label: str):
    """Context manager that prints a timed block with ▶/✓ markers."""
    global _depth
    indent = _PREFIX * _depth
    print(f"{indent}▶ {label} ...", flush=True)
    _depth += 1
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        _depth -= 1
        indent = _PREFIX * _depth
        # Right-align the time value for easy scanning
        msg = f"{indent}✓ {label}"
        print(f"{msg:<{_COL}} {elapsed:.3f}s", flush=True)
