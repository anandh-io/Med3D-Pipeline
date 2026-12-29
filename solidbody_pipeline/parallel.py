"""Bound CPU work to independent arrays. Slicer and progress stay on the caller."""
from concurrent.futures import ThreadPoolExecutor
import os


CPU_BUDGET = max(1, min(20, (os.cpu_count() or 1) - 4))


def ordered_map(function, items, limit=8, scratch_bytes=0):
    """At most one batch of results is retained, even for a large CT."""
    workers = min(CPU_BUDGET, limit, len(items))
    if scratch_bytes:
        # Limit temporary arrays to 512 MiB across this pool.
        workers = min(workers, (512 * 1024**2) // scratch_bytes)
    if workers < 2:
        yield from map(function, items)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="Med3D-CPU") as pool:
        for start in range(0, len(items), workers):
            yield from pool.map(function, items[start:start + workers])
