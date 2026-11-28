
import pandas as pd
from pathlib import Path

# Define repository paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "tourism.csv"

# Expected columns based on the project data dictionary
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "PitchSatisfactionScore",
    "ProductPitched",
    "NumberOfFollowups",
    "DurationOfPitch"
]

# Check whether dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

# Load dataset
df = pd.read_csv(DATA_PATH)

# Validate expected columns
missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

# Registration summary
print("================================")
print("TOURISM DATA REGISTRATION")
print("================================")

print("\nDataset registered successfully!")

print("\nDataset Location:")
print(DATA_PATH)

print("\nDataset Shape:")
print(df.shape)

print("\nExpected Columns Validation:")
print("All expected columns are present.")

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Variable Distribution:")
print(df["ProdTaken"].value_counts())

print("\nDataset Information:")
print(df.info())

print("\nDATA REGISTRATION COMPLETED!")
