
import pandas as pd

# Load cleaned accident dataset
df = pd.read_csv(
    "data/processed/cleaned_accident_data.csv"
)

# Select only required columns
required_columns = [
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

# Keep selected columns
small_df = df[required_columns].copy()

# Save smaller dataset
small_df.to_csv(
    "data/processed/accident_dashboard_data.csv",
    index=False
)

print("Smaller accident dataset created!")
print("Total records:", len(small_df))
print("Total columns:", len(small_df.columns))
print(small_df.head())
