import pandas as pd

PANELS = ["HIV", "HBV", "HCV", "Syphilis"]

def policy_decision(results):
    for p in PANELS:
        if results.get(p) not in (0, 1):
            return "HOLD"        # missing or invalid
        if results[p] == 1:
            return "HOLD"        # reactive
    return "RELEASE"

def final_decision(results, model):
    flags = [[1 if results.get(p) == 1 else 0 for p in PANELS]]
    X = pd.DataFrame(flags, columns=[f"{p}_reactive" for p in PANELS])
    tree_says_safe = model.predict(X)[0] == 0
    if tree_says_safe and policy_decision(results) == "RELEASE":
        return "RELEASE"
    return "HOLD"