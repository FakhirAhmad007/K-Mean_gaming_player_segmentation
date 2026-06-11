"""
kmeans_pipeline.py
Part B: Full K-Means pipeline — scaling, K sweep, elbow + silhouette,
        final model, cluster statistics, and 3 manual predictions.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

np.random.seed(42)

# ── 1. Load data ────────────
df = pd.read_csv('my_dataset.csv')
feature_cols = ['hours_per_week', 'kd_ratio', 'monthly_spend_usd', 'social_score']
X = df[feature_cols].values

# ── 2. Scale ─────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. K sweep (K = 2 … 10) ────────────────
inertias   = []
sil_scores = []
K_range    = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

print("K    Inertia    Silhouette")
for k, iner, sil in zip(K_range, inertias, sil_scores):
    print(f"{k:2d}   {iner:9.2f}   {sil:.4f}")

# ── 4. Elbow + Silhouette dual plot ──────────
OPTIMAL_K = 3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('K-Means Model Selection', fontsize=15, fontweight='bold')

# Elbow
ax1.plot(list(K_range), inertias, 'o-', color='#0ea5e9', linewidth=2, markersize=7)
ax1.axvline(x=OPTIMAL_K, color='#f43f5e', linestyle='--', linewidth=2,
            label=f'Optimal K={OPTIMAL_K}')
ax1.annotate(f'K={OPTIMAL_K}\nInertia={inertias[OPTIMAL_K-2]:.0f}',
             xy=(OPTIMAL_K, inertias[OPTIMAL_K-2]),
             xytext=(OPTIMAL_K+1, inertias[OPTIMAL_K-2]+50),
             arrowprops=dict(arrowstyle='->', color='black'),
             fontsize=10, color='#f43f5e')
ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
ax1.set_ylabel('Inertia (Within-cluster SSE)', fontsize=12)
ax1.set_title('Elbow Curve', fontsize=13)
ax1.legend()
ax1.grid(alpha=0.3)

# Silhouette
ax2.plot(list(K_range), sil_scores, 's-', color='#8b5cf6', linewidth=2, markersize=7)
ax2.axvline(x=OPTIMAL_K, color='#f43f5e', linestyle='--', linewidth=2,
            label=f'Optimal K={OPTIMAL_K}')
ax2.annotate(f'K={OPTIMAL_K}\nScore={sil_scores[OPTIMAL_K-2]:.3f}',
             xy=(OPTIMAL_K, sil_scores[OPTIMAL_K-2]),
             xytext=(OPTIMAL_K+1, sil_scores[OPTIMAL_K-2]-0.03),
             arrowprops=dict(arrowstyle='->', color='black'),
             fontsize=10, color='#f43f5e')
ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
ax2.set_ylabel('Silhouette Score', fontsize=12)
ax2.set_title('Silhouette Scores', fontsize=13)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved elbow_silhouette.png")

# ── 5. Final model ─────────────
kmeans_final = KMeans(n_clusters=OPTIMAL_K, n_init=10, random_state=42)
df['cluster'] = kmeans_final.fit_predict(X_scaled)

print("\n── Cluster Sizes ──")
print(df['cluster'].value_counts().sort_index())

centroids_orig = scaler.inverse_transform(kmeans_final.cluster_centers_)
centroid_df = pd.DataFrame(centroids_orig, columns=feature_cols)
centroid_df.index.name = 'cluster'
print("\n── Centroids (original scale) ──")
print(centroid_df.round(2))

# ── 6. Predict 3 hand-crafted points ────────
new_points = pd.DataFrame({
    'hours_per_week':    [32.0,  14.0,  4.0],
    'kd_ratio':          [1.9,    1.1,   0.6],
    'monthly_spend_usd': [18.0, 155.0,   3.0],
    'social_score':      [20.0,  80.0,  55.0],
})
new_scaled = scaler.transform(new_points.values)
preds = kmeans_final.predict(new_scaled)
cluster_names = {0: 'Whales', 1: 'Casuals', 2: 'Grinders'}

print("\n── Predictions for 3 new players ──")
for i, (pred, (_, row)) in enumerate(zip(preds, new_points.iterrows())):
    print(f"  Player {i+1}: {row.to_dict()} → Cluster {pred} ({cluster_names.get(pred, '?')})")

# Save labelled dataset
df.to_csv('my_dataset_clustered.csv', index=False)
print("\n✅ Pipeline complete")

# Export objects for use in visualizations.py
with open('model_objects.pkl', 'wb') as f:
    pickle.dump({'kmeans': kmeans_final, 'scaler': scaler, 'df': df,
                 'X_scaled': X_scaled, 'feature_cols': feature_cols,
                 'OPTIMAL_K': OPTIMAL_K}, f)
print("✅ Saved model_objects.pkl")