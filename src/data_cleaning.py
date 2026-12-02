
import pandas as pd
from pathlib import Path

# Create processed data folder
output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

# =====================================
# 1. CLEAN SMART CITY TRAFFIC DATA
# =====================================

traffic = pd.read_csv(
    "data/raw/smart_city_traffic_mobility.csv"
)

print("TRAFFIC DATA CLEANING")
print("Original shape:", traffic.shape)

# Remove exact duplicate rows
traffic = traffic.drop_duplicates()

# Convert timestamp to datetime
traffic["timestamp"] = pd.to_datetime(
    traffic["timestamp"], errors="coerce"
)

# Create date-based features
traffic["traffic_date"] = traffic["timestamp"].dt.date
traffic["traffic_hour"] = traffic["timestamp"].dt.hour
traffic["traffic_month"] = traffic["timestamp"].dt.month
traffic["traffic_weekday"] = traffic["timestamp"].dt.day_name()

traffic["is_weekend"] = (
    traffic["timestamp"].dt.dayofweek >= 5
).astype("int")

# Create peak-hour feature
traffic["is_peak_hour"] = traffic["traffic_hour"].isin(
    [7, 8, 9, 17, 18, 19]
).astype("int")

# Fill missing numerical values except coordinates
traffic_numeric = traffic.select_dtypes(
    include="number"
).columns.tolist()

for column in traffic_numeric:
    if column not in ["latitude", "longitude"]:
        traffic[column] = traffic[column].fillna(
            traffic[column].median()
        )

# Fill missing categorical values
traffic_categorical = traffic.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for column in traffic_categorical:
    traffic[column] = traffic[column].fillna("Unknown")

# Save cleaned traffic data
traffic.to_csv(
    output_folder / "cleaned_traffic_data.csv",
    index=False
)

print("Cleaned traffic shape:", traffic.shape)
print("Traffic cleaning completed!")


# =====================================
# 2. CLEAN ROAD ACCIDENT DATA
# =====================================

accident = pd.read_csv(
    "data/raw/Road Accident Data.csv"
)

print("\nROAD ACCIDENT DATA CLEANING")
print("Original shape:", accident.shape)

# Remove exact duplicate rows
accident = accident.drop_duplicates()

# Convert accident date
accident["Accident Date"] = pd.to_datetime(
    accident["Accident Date"], errors="coerce"
)

# Create date-based features
accident["Accident_Year"] = (
    accident["Accident Date"].dt.year
)

accident["Accident_Month"] = (
    accident["Accident Date"].dt.month
)

accident["Accident_Weekday"] = (
    accident["Accident Date"].dt.day_name()
)

# Extract accident hour
accident["Accident_Hour"] = pd.to_datetime(
    accident["Time"].astype(str),
    format="%H:%M",
    errors="coerce"
).dt.hour

# Create peak-hour feature
accident["Is_Peak_Hour"] = accident[
    "Accident_Hour"
].isin([7, 8, 9, 17, 18, 19]).astype("int")

# Fill missing numerical values
accident_numeric = accident.select_dtypes(
    include="number"
).columns.tolist()

for column in accident_numeric:
    if column not in ["Latitude", "Longitude"]:
        accident[column] = accident[column].fillna(
            accident[column].median()
        )

# Fill missing categorical values
accident_categorical = accident.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for column in accident_categorical:
    accident[column] = accident[column].fillna("Unknown")

# Save cleaned accident data
accident.to_csv(
    output_folder / "cleaned_accident_data.csv",
    index=False
)

print("Cleaned accident shape:", accident.shape)
print("Accident cleaning completed!")

print("\nBoth datasets cleaned and saved successfully!")
