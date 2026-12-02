
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the cleaned accident dataset
input_file = "data/processed/cleaned_accident_data.csv"

print("Loading accident dataset...")
df = pd.read_csv(input_file)

print("Original rows:", len(df))

# Required columns for Power BI
columns = [
    "Accident_Index",
    "Accident Date",
    "Time",
    "Accident_Severity",
    "Number_of_Casualties",
    "Number_of_Vehicles",
    "Weather_Conditions",
    "Day_of_Week",
    "Urban_or_Rural_Area",
    "Latitude",
    "Longitude"
]

# Check whether required columns exist
missing = [col for col in columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Keep only required columns
df = df[columns].copy()

# Create a sample of up to 15,000 rows
sample_size = min(15000, len(df))

# Preserve accident severity proportions
sample_df, _ = train_test_split(
    df,
    train_size=sample_size,
    stratify=df["Accident_Severity"],
    random_state=42
)

# Save the smaller dataset
output_file = "data/processed/accident_sample_15000.csv"

sample_df.to_csv(output_file, index=False)

print("\nSample created successfully!")
print("Sample rows:", len(sample_df))
print("Sample columns:", len(sample_df.columns))
print("\nAccident severity distribution:")
print(sample_df["Accident_Severity"].value_counts())
print("\nSaved to:", output_file)
