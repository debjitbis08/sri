"""Summarize the G-K4-1 presentation episodes on given seeds: outcome, steps and which objects were picked up."""
import sys

from outreach.tools import build_k4_analogy_page as B

NAMES = ("key-role object", "ball")
for seed in map(int, sys.argv[1:]):
    trace, _ = B.build(seed)
    for name, ep in zip(("familiar", "lookalike", "return"), trace["episodes"]):
        frames = ep["frames"]
        picks = [NAMES[f["carry"]] for f in frames if f["action"] == "Try a pickup" and f["changed"] and f["carry"] >= 0]
        probes = sum(1 for f in frames if f["action"] == "Try a pickup" and ep["decoy"] and f["target"] == list(ep["decoy"]))
        print(seed, name, "solved", ep["solved"], "steps", len(frames) - 1, "of", ep["budget"], "pickups", picks,
              "lookalike probes", probes, "door open", frames[-1]["doorOpen"])
    print(seed, "gate passed", trace["gate"]["passed"])
