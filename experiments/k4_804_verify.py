"""Check k4_804_paired streams against the saved Step-(a) receipts (seed 804; read-only).

  python experiments/k4_804_verify.py <stream.json> <receipt.json.gz>
Prints, per streamed stage, whether every per-episode field the stream recorded equals the receipt.
"""

from __future__ import annotations

import gzip
import json
import sys


def main() -> None:
    s = json.load(open(sys.argv[1], encoding="utf-8"))
    rc = json.loads(gzip.open(sys.argv[2]).read())["arms"][s["arm"]]
    rc = rc.get("stages", rc)
    for st, r in s["stages"].items():
        bad = [k for k in r if r[k] != rc[st][k]]
        print(f"{s['arm']} {st}: {'identical' if not bad else 'DIFFERS in ' + ','.join(bad)} solved={sum(r['ep_solved'])}")
    print("entry sha (first 12):", {k: v[:12] for k, v in s["entry_sha"].items()})


if __name__ == "__main__":
    main()
