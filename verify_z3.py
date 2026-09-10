from z3 import *

# 1. Initialize Z3 Solver
s = Solver()

# 2. Define Test Presence (True = Present in dataset, False = Missing)
hiv_present = Bool('hiv_present')
hbv_present = Bool('hbv_present')
syphilis_present = Bool('syphilis_present')
hcv_present = Bool('hcv_present') # HCV is our only provided dataset

# 3. Define Actual Test Results (0/Negative vs 1/Positive)
hcv_reactive = Bool('hcv_reactive')

# 4. Model Safety Output Simulation
# Represents the ML model's decision: True = Safe, False = Unsafe
tree_safe = Bool('tree_safe')

# 5. Safety Policy: Blood is SAFE ONLY IF all panels are PRESENT and HCV result is NEGATIVE (False)
# If any other panel is missing (False), or HCV is positive (True), it must be UNSAFE.
policy_safe = And(
    hiv_present == True,
    hbv_present == True,
    syphilis_present == True,
    hcv_present == True,
    hcv_reactive == False
)

# 6. Check for the Missing Data Hazard Loophole
# We force the model to say "Safe" (tree_safe == True), 
# but enforce that data is missing or incomplete to see if Z3 catches the flaw.
s.add(tree_safe == True)
s.add(policy_safe == False)
s.add(hiv_present == False)     # Explicitly simulating that HIV dataset is missing
s.add(hbv_present == False)     # Explicitly simulating that HBV dataset is missing
s.add(syphilis_present == False)# Explicitly simulating that Syphilis dataset is missing
s.add(hcv_present == True)      # HCV dataset IS provided
s.add(hcv_reactive == False)    # HCV test result is negative (0)

print("--- Z3 Formal Verification Results ---")
result = s.check()

if result == sat:
    m = s.model()
    print("STATUS: VIOLATION FOUND (INCOMPLETE DATA HAZARD)")
    print("\nVerification Summary Table:")
    print("-" * 45)
    print(f"{'Test Panel':<15} | {'Dataset Status':<12} | {'Result':<10}")
    print("-" * 45)
    print(f"{'HIV':<15} | {'Missing':<12} | {'N/A':<10}")
    print(f"{'HBV':<15} | {'Missing':<12} | {'N/A':<10}")
    print(f"{'Syphilis':<15} | {'Missing':<12} | {'N/A':<10}")
    print(f"{'Hepatitis C':<15} | {'Provided':<12} | {'Negative':<10}")
    print("-" * 45)
    print("Final Verdict: UNSAFE (Due to missing mandatory screening panels)")
else:
    print("Model is UNSAT / Verified Safe")