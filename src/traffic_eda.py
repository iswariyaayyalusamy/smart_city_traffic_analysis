import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/raw/smart_city_traffic_mobility.csv")

# Traffic volume by location
location_traffic = (
    df.groupby("city_zone")["vehicle_count"]
    .mean()
    .sort_values(ascending=False)
)

location_traffic.plot(kind="bar", figsize=(10, 5))
plt.title("Average Traffic Volume by Location")
plt.ylabel("Average Vehicle Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Traffic volume by hour
hourly_traffic = df.groupby("hour")["vehicle_count"].mean()

hourly_traffic.plot(kind="line", marker="o")
plt.title("Hourly Traffic Volume")
plt.xlabel("Hour")
plt.ylabel("Average Vehicle Count")
plt.grid()
plt.show()

# 1. Traffic volume by weekday
weekday_traffic = (
    df.groupby("day_of_week")["vehicle_count"]
    .mean()
)

weekday_traffic.plot(kind="bar", figsize=(10, 5))
plt.title("Average Traffic Volume by Weekday")
plt.xlabel("Day of Week")
plt.ylabel("Average Vehicle Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 2. Average speed by hour
hourly_speed = (
    df.groupby("hour")["average_speed"]
    .mean()
)

hourly_speed.plot(kind="line", marker="o", figsize=(10, 5))
plt.title("Average Vehicle Speed by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Speed")
plt.grid()
plt.tight_layout()
plt.show()


# 3. Traffic congestion by city zone
zone_congestion = (
    df.groupby("city_zone")["congestion_score"]
    .mean()
    .sort_values(ascending=False)
)

zone_congestion.plot(kind="bar", figsize=(10, 5))
plt.title("Average Traffic Congestion by City Zone")
plt.xlabel("City Zone")
plt.ylabel("Average Congestion Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 4. Weather conditions vs average speed
weather_speed = (
    df.groupby("weather_condition")["average_speed"]
    .mean()
    .sort_values(ascending=False)
)

weather_speed.plot(kind="bar", figsize=(10, 5))
plt.title("Weather Conditions vs Average Traffic Speed")
plt.xlabel("Weather Condition")
plt.ylabel("Average Speed")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
