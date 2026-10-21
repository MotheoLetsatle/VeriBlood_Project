import itertools
import joblib
from policy import final_decision

model = joblib.load("veriblood_tree.joblib")
ok = {"HIV": 0, "HBV": 0, "HCV": 0, "Syphilis": 0}

assert final_decision(ok, model) == "RELEASE"                  # normal
assert final_decision({**ok, "HIV": 1}, model) == "HOLD"       # reactive
assert final_decision({**ok, "HBV": None}, model) == "HOLD"    # missing
assert final_decision({**ok, "HCV": 5}, model) == "HOLD"       # invalid
hazard = {"HIV": None, "HBV": None, "HCV": 0, "Syphilis": None}
assert final_decision(hazard, model) == "HOLD"                 # proposal's hazard case
print("All tests passed")

# Exhaustive: every combination of non-reactive (0), reactive (1) and missing (None)
for combo in itertools.product((0, 1, None), repeat=4):
    res = dict(zip(["HIV", "HBV", "HCV", "Syphilis"], combo))
    expected = "RELEASE" if all(v == 0 for v in combo) else "HOLD"
    assert final_decision(res, model) == expected
print("All 81 combinations match the specification")