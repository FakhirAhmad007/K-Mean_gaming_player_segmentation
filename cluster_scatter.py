"""
cluster_scatter.py — standalone script (Part C, Viz 1)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

np.random.seed(42)
df = pd.read_csv('C:\Users\HP\Downloads\lab05_kmeans_student\my_dataset.csv')
feature_cols = ['hours_per_week', 'kd_ratio', 'monthly_spend_usd', 'social_score']
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df[feature_cols].values)
kmeans   = KMeans(n_clusters=3, n_init=10, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

COLORS = ['#14b8a6', '#8b5cf6', '#f43f5e']
NAMES  = {0: 'Whales', 1: 'Casuals', 2: 'Grinders'}

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')

for c in range(3):
    mask = df['cluster'] == c
    ax.scatter(df.loc[mask, 'hours_per_week'], df.loc[mask, 'monthly_spend_usd'],
               c=COLORS[c], label=f'Cluster {c}: {NAMES[c]}',
               alpha=0.65, s=50, edgecolor='white', linewidth=0.3)

centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(centroids_orig[:, 0], centroids_orig[:, 2],
           c='white', marker='*', s=500, edgecolor='gold',
           linewidth=2, zorder=10, label='Centroids')

ax.set_xlabel('Hours per Week', fontsize=13, color='white')
ax.set_ylabel('Monthly Spend (USD)', fontsize=13, color='white')
ax.set_title('K-Means Clustering: Gaming Player Profiles (K=3)',
             fontsize=15, color='white', fontweight='bold')
ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white', fontsize=11)
ax.grid(alpha=0.2, color='white')
ax.tick_params(colors='white')
plt.tight_layout()
plt.savefig('C:\Users\HP\Downloads\lab05_kmeans_student\cluster_scatter.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')
plt.close()
print("✅ cluster_scatter.png")
