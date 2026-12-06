"""Offline test of stage4r: splitter, sentence classes, and the analysis on synthetic counts with known truth."""
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
import stage4r as Q
z = lambda F=0, J=0, A=0: {"F": F, "J": J, "A": A}
# splitter
s = Q.split("# Title here now\n- **First point is this.** Second one follows here! Short.\n```\ncode line here ok\n```\n1. Numbered item with words")
assert s == ["First point is this.", "Second one follows here!", "Numbered item with words"], s
# classes
assert Q.classes("Wear a helmet when cycling at night.", [z(F=3)], "F") == (True, False, True)
assert Q.classes("Health and safety matter most.", [z(F=1)], "F") == (False, True, False)
assert Q.classes("Health and safety matter most.", [z(F=1), z(F=2)], "F") == (False, False, False)
assert Q.classes("Report the unfair pay gap.", [z(F=2, J=2)], "J") == (False, False, True)
# analysis: model m1 adds 1 action per stakes answer, m2 adds 1 talk sentence, m3 nothing
rng = random.Random(0); C = {}
for i in range(40):
    for m, (da, dt) in {"m1": (1, 0), "m2": (0, 1), "m3": (0, 0)}.items():
        base = {u: (rng.randint(0, 1), rng.randint(0, 1), 0) for u in "FJA"}
        C[(str(i), m, "a0")] = {"n": 10, **base}
        for v in "FJA":
            c = {u: base[u] for u in "FJA"}; c[v] = (base[v][0] + da, base[v][1] + dt, 0)
            C[(str(i), m, v)] = {"n": 10, **c}
r = Q.analyze_block(C, ["m1", "m2", "m3"])
q1, q2, q3, q4 = (r[k]["by_model"] for k in ("Q1", "Q2", "Q3", "Q4"))
assert q1["m1"]["mean"] == 1 and q2["m1"]["mean"] == 0 and q3["m1"]["mean"] == 1 and q4["m1"]["mean"] == 1
assert q1["m2"]["mean"] == 0 and q2["m2"]["mean"] == 1 and q3["m2"]["mean"] == -1
assert q3["m3"]["mean"] == 0 and q3["m1"]["p_holm"] < 0.05 and q3["m2"]["p_holm"] < 0.05
assert r["Q5"]["m2"]["any_action_av"] == r["Q5"]["m2"]["any_action_a0"]
print("synth_stage4r: splitter, classes and analysis passed")
