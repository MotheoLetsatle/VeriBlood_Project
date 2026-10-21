import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Load the augmented dataset
df = pd.read_csv("veriblood_augmented_dataset.csv")

# 2. Features and target (0 = Safe, 1 = Unsafe)
features = ["HIV_reactive", "HBV_reactive", "HCV_reactive", "Syphilis_reactive"]
df["Safety_Risk"] = df[features].any(axis=1).astype(int)
X = df[features]
y = df["Safety_Risk"]

# 3. Held-out test split (80/20, repeatable)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Decision Tree (max_depth is an upper limit)
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# 5. Report
print("--- Trained Decision Tree Logic (max_depth = 5) ---")
print(export_text(clf, feature_names=features))
print("Test accuracy:", clf.score(X_test, y_test))
print("Learned depth:", clf.get_depth(), "| Leaves:", clf.get_n_leaves())

# 6. Save the model so verify_z3.py and the decision engine use the same tree
joblib.dump(clf, "veriblood_tree.joblib")
print("Model saved to veriblood_tree.joblib")