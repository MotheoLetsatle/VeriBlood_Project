import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Load the augmented dataset
df = pd.read_csv("veriblood_augmented_dataset.csv")

# 2. Target: Eligible only if ALL TTI tests are non-reactive (0 = Safe, 1 = Unsafe)
df["Safety_Risk"] = (
    df[["HIV_reactive", "HBV_reactive", "HCV_reactive", "Syphilis_reactive"]]
    .any(axis=1)
    .astype(int)
)

# 3. Features & Target selection
features = ["HIV_reactive", "HBV_reactive", "HCV_reactive", "Syphilis_reactive"]
X = df[features]
y = df["Safety_Risk"]

# 4. Train max depth-5 Decision Tree
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X, y)

# 5. Output decision tree logic
tree_rules = export_text(clf, feature_names=features)
print("--- Trained Decision Tree Logic (Max Depth = 5) ---")
print(tree_rules)