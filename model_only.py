import joblib, pandas as pd

m = joblib.load('veriblood_tree.joblib')
cols = ['HIV_reactive', 'HBV_reactive', 'HCV_reactive', 'Syphilis_reactive']

# Proposal case: HCV negative, other three panels missing -> all become 0
case = [0, 0, 0, 0]

result = m.predict(pd.DataFrame([case], columns=cols))[0]

print("Model input (HIV, HBV, HCV, Syphilis):", case)
print("Model output:", result, "->", "SAFE" if result == 0 else "RISK")