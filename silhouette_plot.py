"""
silhouette_plot.py  — standalone script (Part C, Viz 3)
Produces silhouette_plot.png for the optimal K=3 model.
"""
# (Full implementation is in visualizations.py — this file is the
#  self-contained version as required by the submission checklist.)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

np.random.seed(42)

df = pd.read_csv('C:\Users\HP\Downloads\lab05_kmeans_student\my_dataset.csv')
feature_cols = ['hours_per_week', 'kd_ratio', 'monthly_spend_usd', 'social_score']
X_scaled = StandardScaler().fit_transform(df[feature_cols].values)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_scaled)

sil_values = silhouette_samples(X_scaled, labels)
avg_score  = silhouette_score(X_scaled, labels)

COLORS = ['#14b8a6', '#8b5cf6', '#f43f5e']
NAMES  = {0: 'Whales', 1: 'Casuals', 2: 'Grinders'}

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')

y_lower = 10
for c in range(3):
    cluster_sil = np.sort(sil_values[labels == c])
    size = len(cluster_sil)
    ax.fill_betweenx(np.arange(y_lower, y_lower + size), 0, cluster_sil,
                     alpha=0.8, color=COLORS[c])
    ax.text(-0.06, y_lower + size / 2, f'Cluster {c}\n{NAMES[c]}',
            ha='right', va='center', fontsize=10, color=COLORS[c], fontweight='bold')
    y_lower += size + 12

ax.axvline(x=avg_score, color='gold', linestyle='--', linewidth=2,
           label=f'Avg Silhouette = {avg_score:.3f}')
ax.set_xlabel('Silhouette Coefficient', fontsize=13, color='white')
ax.set_ylabel('Data Points (grouped by cluster)', fontsize=12, color='white')
ax.set_title('Silhouette Plot — K-Means (K=3)', fontsize=15,
             color='white', fontweight='bold')
ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white')
ax.grid(alpha=0.2, color='white')
ax.tick_params(colors='white')
plt.tight_layout()
plt.savefig('C:\Users\HP\Downloads\lab05_kmeans_student\silhouette_plot.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')
plt.close()
print("✅ silhouette_plot.png")
