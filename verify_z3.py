import time
from z3 import *

# --- Load the trained tree ---
panels = ["HIV", "HBV", "HCV", "Syphilis"]
import joblib
clf = joblib.load("veriblood_tree.joblib")

# --- Z3 variables: presence and result of each panel ---
present  = {p: Bool(f"{p}_present")  for p in panels}
reactive = {p: Bool(f"{p}_reactive") for p in panels}

# What the tree actually sees: a missing panel reads as 0, same as non-reactive
seen = {p: And(present[p], reactive[p]) for p in panels}

# --- Tree -> Boolean paths (booleans split at <= 0.5, so left = False) ---
t = clf.tree_
def paths(node, conds):
    if t.children_left[node] == -1:
        yield conds, clf.classes_[t.value[node][0].argmax()]
        return
    v = seen[panels[t.feature[node]]]
    yield from paths(t.children_left[node],  conds + [Not(v)])
    yield from paths(t.children_right[node], conds + [v])

safe_paths = [And(c) if c else BoolVal(True) for c, cls in paths(0, []) if cls == 0]
tree_safe = Or(safe_paths) if safe_paths else BoolVal(False)

# --- Safety policy: all panels present AND all non-reactive ---
policy_safe = And([And(present[p], Not(reactive[p])) for p in panels])

# --- Final decision with the policy gate ---
release = And(tree_safe, policy_safe)

def run(name, query):
    s = Solver()
    s.add(query)
    t0 = time.time()
    r = s.check()
    ms = (time.time() - t0) * 1000
    print(f"\n{name}\nResult: {r}  ({ms:.1f} ms)")
    if r == sat:
        m = s.model()
        print("VIOLATION FOUND. Counterexample:")
        for p in panels:
            pr = is_true(m.eval(present[p], model_completion=True))
            rx = is_true(m.eval(reactive[p], model_completion=True))
            print(f"  {p:<9} {'Present' if pr else 'MISSING':<8} {('Reactive' if rx else 'Non-reactive') if pr else 'N/A'}")
    else:
        print("VERIFIED: no violation exists in the defined domain.")

print("--- Z3 Formal Verification Results ---")
run("CHECK 1: model only. Can tree say SAFE while the policy says HOLD?",
    And(tree_safe, Not(policy_safe)))
run("CHECK 2: with policy gate. Can the system RELEASE while the policy says HOLD?",
    And(release, Not(policy_safe)))
run("CHECK 1b: proposal example (HCV negative, other three panels missing)",
    And(tree_safe, Not(policy_safe),
        present["HCV"], Not(reactive["HCV"]),
        Not(present["HIV"]), Not(present["HBV"]), Not(present["Syphilis"])))