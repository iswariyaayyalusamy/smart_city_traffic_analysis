
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load accident dataset
df = pd.read_csv("data/raw/Road Accident Data.csv")

# Convert accident date
df["Accident Date"] = pd.to_datetime(
    df["Accident Date"], errors="coerce"
)

# Display dataset information
print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

# 1. Accidents by severity
severity = df["Accident_Severity"].value_counts()

severity.plot(kind="bar", figsize=(8, 5))
plt.title("Accidents by Severity")
plt.xlabel("Accident Severity")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 2. Accidents by weekday
weekday = df["Day_of_Week"].value_counts().sort_index()

weekday.plot(kind="bar", figsize=(8, 5))
plt.title("Accidents by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Number of Accidents")
plt.tight_layout()
plt.show()

# 3. Accidents by weather condition
weather = df["Weather_Conditions"].value_counts().head(10)

weather.plot(kind="bar", figsize=(10, 5))
plt.title("Top 10 Weather Conditions in Accidents")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4. Accidents by hour
df["Accident_Hour"] = pd.to_datetime(
    df["Time"], format="%H:%M", errors="coerce"
).dt.hour

hourly_accidents = df["Accident_Hour"].value_counts().sort_index()

hourly_accidents.plot(
    kind="line", marker="o", figsize=(10, 5)
)
plt.title("Accidents by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Accidents")
plt.grid()
plt.tight_layout()
plt.show()

# 5. Accidents by urban/rural area
area = df["Urban_or_Rural_Area"].value_counts()

area.plot(kind="pie", autopct="%1.1f%%", figsize=(7, 7))
plt.title("Accidents: Urban vs Rural")
plt.ylabel("")
plt.tight_layout()
plt.show()

print("\nRoad Accident EDA completed!")
