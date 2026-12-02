
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Create output folders
Path("models").mkdir(exist_ok=True)
Path("outputs/models").mkdir(parents=True, exist_ok=True)

# 1. Load cleaned traffic dataset
df = pd.read_csv(
    "data/processed/cleaned_traffic_data.csv"
)

print("Dataset loaded:", df.shape)

# 2. Aggregate traffic data by road
road_data = df.groupby("road_id").agg({
    "vehicle_count": "mean",
    "average_speed": "mean",
    "congestion_score": "mean",
    "average_wait_time": "mean"
}).reset_index()

# Remove rows with missing values in clustering features
features = [
    "vehicle_count",
    "average_speed",
    "congestion_score",
    "average_wait_time"
]

road_data = road_data.dropna(subset=features)

print("Road records:", road_data.shape)

# 3. Scale numerical features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    road_data[features]
)

# 4. Find the best number of clusters
silhouette_scores = {}

for k in range(2, 8):
    if len(road_data) <= k:
        continue

    kmeans_test = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans_test.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_scores[k] = score

    print(f"Clusters: {k}, Silhouette Score: {score:.3f}")

if not silhouette_scores:
    raise ValueError("Not enough road records for clustering.")

best_k = max(
    silhouette_scores,
    key=silhouette_scores.get
)

print("\nBest number of clusters:", best_k)

# 5. Train final K-Means model
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

road_data["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Analyze cluster profiles
cluster_profile = road_data.groupby("Cluster")[features].mean()

print("\nCluster Profiles:")
print(cluster_profile)

# 7. Save cluster results
road_data.to_csv(
    "outputs/models/road_clusters.csv",
    index=False
)

cluster_profile.to_csv(
    "outputs/models/cluster_profiles.csv"
)

joblib.dump(
    {"model": kmeans, "scaler": scaler},
    "models/road_clustering_model.pkl"
)

# 8. Visualize clusters
plt.figure(figsize=(10, 6))

plt.scatter(
    road_data["average_speed"],
    road_data["congestion_score"],
    c=road_data["Cluster"],
    cmap="viridis",
    s=60
)

plt.title("Road Segmentation Using K-Means")
plt.xlabel("Average Speed")
plt.ylabel("Congestion Score")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig(
    "outputs/models/road_clustering.png"
)

plt.show()

# 9. Display silhouette scores
plt.figure(figsize=(8, 5))

plt.plot(
    list(silhouette_scores.keys()),
    list(silhouette_scores.values()),
    marker="o"
)

plt.title("Silhouette Score for Different K Values")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.grid()
plt.tight_layout()

plt.savefig(
    "outputs/models/silhouette_scores.png"
)

plt.show()

print("\nRoad clustering completed successfully!")
