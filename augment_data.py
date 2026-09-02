import pandas as pd
import numpy as np

# 1. Load the original Kaggle dataset from your folder
input_filename = "base_clinical_data.csv"
output_filename = "veriblood_augmented_dataset.csv"

df = pd.read_csv(input_filename)
num_rows = len(df)

# 2. Set seed so the synthetic values remain identical every run
np.random.seed(42)

# 3. Augment Missing TTI Markers (95% Non-Reactive / Negative, 5% Reactive)
df["HIV_reactive"] = np.random.choice([False, True], size=num_rows, p=[0.95, 0.05])
df["HBV_reactive"] = np.random.choice([False, True], size=num_rows, p=[0.95, 0.05])
df["HCV_reactive"] = np.random.choice([False, True], size=num_rows, p=[0.95, 0.05])
df["Syphilis_reactive"] = np.random.choice([False, True], size=num_rows, p=[0.95, 0.05])

# 4. Augment Blood Grouping & Compatibility Markers
df["ABO_group"] = np.random.choice(["A", "B", "AB", "O"], size=num_rows, p=[0.25, 0.20, 0.05, 0.50])
df["RhD_type"] = np.random.choice(["Positive", "Negative"], size=num_rows, p=[0.85, 0.15])
df["RedCell_Antibodies_Detected"] = np.random.choice([False, True], size=num_rows, p=[0.98, 0.02])
df["Crossmatch_Incompatible"] = np.random.choice([False, True], size=num_rows, p=[0.97, 0.03])

# 5. Save the complete augmented dataset
df.to_csv(output_filename, index=False)
print(f"Successfully generated '{output_filename}' with {num_rows} total rows!")