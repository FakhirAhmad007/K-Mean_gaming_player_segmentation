"""
visualizations.py
Part C: Cluster scatter, silhouette plot, feature distribution by cluster,
         plus scaling comparison.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
import pickle

# ── Load saved objects ──
with open('model_objects.pkl', 'rb') as f:     
    objs = pickle.load(f)

kmeans       = objs['kmeans']
scaler       = objs['scaler']
df           = objs['df']
X_scaled     = objs['X_scaled']
feature_cols = objs['feature_cols']
OPTIMAL_K    = objs['OPTIMAL_K']
labels       = df['cluster'].values

COLORS        = ['#14b8a6', '#8b5cf6', '#f43f5e']
CLUSTER_NAMES = {0: 'Whales', 1: 'Casuals', 2: 'Grinders'}


# VIZ 1: 2D Cluster Scatter Plot (hours_per_week vs monthly_spend_usd)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')

for c in range(OPTIMAL_K):
    mask = labels == c
    ax.scatter(df.loc[mask, 'hours_per_week'],
               df.loc[mask, 'monthly_spend_usd'],
               c=COLORS[c], label=f'Cluster {c}: {CLUSTER_NAMES[c]}',
               alpha=0.65, s=50, edgecolor='white', linewidth=0.3)

# Centroids in original scale
centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(centroids_orig[:, 0], centroids_orig[:, 2],
           c='white', marker='*', s=500,
           edgecolor='gold', linewidth=2, zorder=10, label='Centroids')

ax.set_xlabel('Hours per Week', fontsize=13, color='white')
ax.set_ylabel('Monthly Spend (USD)', fontsize=13, color='white')
ax.set_title('K-Means Clustering: Gaming Player Profiles (K=3)', fontsize=15,
             color='white', fontweight='bold')
ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white', fontsize=11)
ax.grid(alpha=0.2, color='white')
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_edgecolor('#334155')

plt.tight_layout()
plt.savefig('cluster_scatter.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')                
plt.close()
print("✅ cluster_scatter.png")


# VIZ 2: Silhouette Plot
# ══════════════════════════════════════════════════════════════════════════════
sil_values = silhouette_samples(X_scaled, labels)
avg_score  = silhouette_score(X_scaled, labels)

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')

y_lower = 10
for c in range(OPTIMAL_K):
    cluster_sil = np.sort(sil_values[labels == c])
    size = len(cluster_sil)
    ax.fill_betweenx(np.arange(y_lower, y_lower + size), 0, cluster_sil,
                     alpha=0.8, color=COLORS[c])
    ax.text(-0.06, y_lower + size / 2, f'Cluster {c}\n{CLUSTER_NAMES[c]}',
            ha='right', va='center', fontsize=10, color=COLORS[c], fontweight='bold')
    y_lower += size + 12

ax.axvline(x=avg_score, color='gold', linestyle='--', linewidth=2,
           label=f'Avg Silhouette = {avg_score:.3f}')
ax.set_xlabel('Silhouette Coefficient', fontsize=13, color='white')
ax.set_ylabel('Data Points (grouped by cluster)', fontsize=12, color='white')
ax.set_title('Silhouette Plot — K-Means (K=3)', fontsize=15,
             color='white', fontweight='bold')
ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white', fontsize=11)
ax.grid(alpha=0.2, color='white')
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_edgecolor('#334155')

plt.tight_layout()
plt.savefig('silhouette_plot.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')                  
plt.close()
print("✅ silhouette_plot.png")

# ══════════════════════════════════════════════════════════════════════════════
# VIZ 3: Feature Distribution by Cluster (violin plots)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('#0f172a')
fig.suptitle('Feature Distributions by Cluster', fontsize=16,
             color='white', fontweight='bold')
axes = axes.flatten()

feature_labels = {
    'hours_per_week':    'Hours per Week',
    'kd_ratio':          'Kill/Death Ratio',
    'monthly_spend_usd': 'Monthly Spend (USD)',
    'social_score':      'Social Score (0-100)',
}

for idx, feat in enumerate(feature_cols):
    ax = axes[idx]
    ax.set_facecolor('#1e293b')
    data_by_cluster = [df.loc[labels == c, feat].values for c in range(OPTIMAL_K)]
    parts = ax.violinplot(data_by_cluster, positions=range(OPTIMAL_K),
                          showmedians=True, showextrema=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(COLORS[i])
        pc.set_alpha(0.7)
    for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
        parts[partname].set_edgecolor('white')
        parts[partname].set_linewidth(1.5)
    ax.axhline(df[feat].median(), color='gold', linestyle=':', linewidth=1.5,
               label='Overall median')
    ax.set_xticks(range(OPTIMAL_K))
    ax.set_xticklabels([f'C{c}: {CLUSTER_NAMES[c]}' for c in range(OPTIMAL_K)],
                       color='white', fontsize=10)
    ax.set_ylabel(feature_labels[feat], color='white', fontsize=11)
    ax.set_title(feature_labels[feat], color='white', fontsize=12)
    ax.tick_params(colors='white')
    ax.grid(alpha=0.2, color='white', axis='y')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')
    if idx == 0:
        ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white', fontsize=9)

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')                    
plt.close()
print("✅ feature_distributions.png")


# VIZ 4: Scaling comparison (with vs without StandardScaler)
# ══════════════════════════════════════════════════════════════════════════════
X_raw      = df[feature_cols].values
km_raw     = KMeans(n_clusters=3, n_init=10, random_state=42)
labels_raw = km_raw.fit_predict(X_raw)
sil_raw    = silhouette_score(X_raw, labels_raw)
sil_scaled = silhouette_score(X_scaled, labels)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0f172a')
fig.suptitle('Effect of Feature Scaling on K-Means (hours vs spend)',
             fontsize=14, color='white', fontweight='bold')

for ax, lbl, title in [
    (ax1, labels_raw, f'WITHOUT Scaling  (Sil={sil_raw:.3f})'),
    (ax2, labels,     f'WITH StandardScaler  (Sil={sil_scaled:.3f})'),
]:
    ax.set_facecolor('#1e293b')
    for c in range(3):
        mask = lbl == c
        ax.scatter(df.loc[mask, 'hours_per_week'],
                   df.loc[mask, 'monthly_spend_usd'],
                   c=COLORS[c], alpha=0.6, s=40, edgecolor='white', linewidth=0.2,
                   label=f'Cluster {c}')
    ax.set_xlabel('Hours per Week', color='white', fontsize=11)
    ax.set_ylabel('Monthly Spend (USD)', color='white', fontsize=11)
    ax.set_title(title, color='white', fontsize=12)
    ax.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white', fontsize=9)
    ax.grid(alpha=0.2, color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')

plt.tight_layout()
plt.savefig('scaling_comparison.png', dpi=150, bbox_inches='tight',
            facecolor='#0f172a')                   
plt.close()
print(f"✅ scaling_comparison.png ")
print("\nAll visualizations done!")