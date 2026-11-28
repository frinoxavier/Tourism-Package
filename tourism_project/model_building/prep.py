
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Define paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "tourism.csv"
OUTPUT_DIR = BASE_DIR / "model_building"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

# Clean inconsistent categories
df["Gender"] = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")

# Remove unnecessary columns
df = df.drop(
    columns=["Unnamed: 0", "CustomerID"],
    errors="ignore"
)

# Define target and predictors
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine predictors and target
train_df = X_train.copy()
train_df["ProdTaken"] = y_train

test_df = X_test.copy()
test_df["ProdTaken"] = y_test

# Save CSV files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\nData preparation completed!")
print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)
