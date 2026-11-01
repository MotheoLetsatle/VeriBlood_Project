import joblib, pandas as pd
m = joblib.load('veriblood_tree.joblib')
print(m.predict(pd.DataFrame([[0,0,0,0]], columns=['HIV_reactive','HBV_reactive','HCV_reactive','Syphilis_reactive'])))