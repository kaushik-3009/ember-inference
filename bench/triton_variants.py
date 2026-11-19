"""Count compiled Triton kernel variants in a cache directory, split by when they were compiled.

Usage: python -m bench.triton_variants <TRITON_CACHE_DIR> [ready_marker_file]

With a marker file holding a Unix timestamp (e.g. written when the server's /health first
succeeded), variants are split into "startup" (compiled before it) and "during_serving" (after
it), with the seconds after ready for each late compile. A late compile is a ~1 s stall on some
request (EVIDENCE E-16, E-17). Start the server with an empty TRITON_CACHE_DIR for this to mean
anything.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sys


def main() -> None:
    cache = sys.argv[1]
    ready = float("inf")
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as fh:
            ready = float(fh.read())
    pre: collections.Counter[str] = collections.Counter()
    post: collections.Counter[str] = collections.Counter()
    late: dict[str, list[float]] = collections.defaultdict(list)
    for f in glob.glob(f"{cache}/*/*.json"):
        if os.path.basename(f).startswith("__grp__"):
            continue
        with open(f) as fh:
            name = json.load(fh).get("name", os.path.basename(f)[:-5])
        t = os.path.getmtime(f)
        if t <= ready:
            pre[name] += 1
        else:
            post[name] += 1
            late[name].append(round(t - ready, 1))
    for k in sorted(set(pre) | set(post)):
        print(f"{k:32s} startup={pre[k]:3d}  during_serving={post[k]:3d}  {sorted(late[k])[:12]}")


if __name__ == "__main__":
    main()
