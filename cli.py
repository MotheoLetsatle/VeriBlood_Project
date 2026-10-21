import joblib
from policy import PANELS, final_decision

model = joblib.load("veriblood_tree.joblib")
results = {}
for p in PANELS:
    a = input(f"{p} result (r = reactive, n = non-reactive, m = missing): ").strip().lower()
    results[p] = {"r": 1, "n": 0, "m": None}.get(a)   # anything else becomes None, so HOLD
print("Decision:", final_decision(results, model))