"""
generate_dataset.py
Domain: Online Gaming Player Profiles
Clusters players by playstyle using 4 numerical features.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 300

# Features:
#   hours_per_week     — avg weekly playtime (range ~1–40 hrs)
#   kd_ratio           — kills/death ratio (range ~0.2–5.0)
#   monthly_spend_usd  — in-game purchases (range ~0–200 USD)
#   social_score       — party/team play index 0–100
# ============================================================

# Cluster 1: "The Grinders" — High hours, decent KD, low spend, low social
c1_n = 100
c1 = {
    'hours_per_week':    np.random.normal(30, 4, c1_n),
    'kd_ratio':          np.random.normal(1.8, 0.4, c1_n),
    'monthly_spend_usd': np.random.normal(20, 8, c1_n),
    'social_score':      np.random.normal(25, 10, c1_n),
}

# Cluster 2: "The Whales" — Moderate hours, average KD, high spend, high social
c2_n = 100
c2 = {
    'hours_per_week':    np.random.normal(15, 4, c2_n),
    'kd_ratio':          np.random.normal(1.2, 0.3, c2_n),
    'monthly_spend_usd': np.random.normal(140, 30, c2_n),
    'social_score':      np.random.normal(75, 12, c2_n),
}

# Cluster 3: "The Casuals" — Low hours, low KD, minimal spend, moderate social
c3_n = 100
c3 = {
    'hours_per_week':    np.random.normal(5, 2, c3_n),
    'kd_ratio':          np.random.normal(0.7, 0.25, c3_n),
    'monthly_spend_usd': np.random.normal(5, 4, c3_n),
    'social_score':      np.random.normal(50, 15, c3_n),
}

df = pd.DataFrame({
    'hours_per_week':    np.concatenate([c1['hours_per_week'],    c2['hours_per_week'],    c3['hours_per_week']]),
    'kd_ratio':          np.concatenate([c1['kd_ratio'],          c2['kd_ratio'],          c3['kd_ratio']]),
    'monthly_spend_usd': np.concatenate([c1['monthly_spend_usd'], c2['monthly_spend_usd'], c3['monthly_spend_usd']]),
    'social_score':      np.concatenate([c1['social_score'],      c2['social_score'],      c3['social_score']]),
})

# Inject realistic noise to blur boundaries
df['hours_per_week']    += np.random.normal(0, 1.0, n)
df['kd_ratio']          += np.random.normal(0, 0.1, n)
df['monthly_spend_usd'] += np.random.normal(0, 5.0, n)
df['social_score']      += np.random.normal(0, 5.0, n)

# Clip to realistic ranges
df['hours_per_week']    = df['hours_per_week'].clip(0.5, 45)
df['kd_ratio']          = df['kd_ratio'].clip(0.1, 6.0)
df['monthly_spend_usd'] = df['monthly_spend_usd'].clip(0, 250)
df['social_score']      = df['social_score'].clip(0, 100)

# Round for realism
df['hours_per_week']    = df['hours_per_week'].round(1)
df['kd_ratio']          = df['kd_ratio'].round(2)
df['monthly_spend_usd'] = df['monthly_spend_usd'].round(2)
df['social_score']      = df['social_score'].round(1)

print(f"Shape: {df.shape}")
print(df.describe().round(2))

df.to_csv('my_dataset.csv', index=False)
print(f"\n✅ Generated {len(df)} records → my_dataset.csv")

with open('kmeans_pipeline.py', 'r') as f:
    code = f.read()

code = code.replace("plt.savefig('elbow_silhouette.png', ...)",
                    "plt.savefig('elbow_silhouette.png', dpi=150, bbox_inches='tight')")

with open('kmeans_pipeline.py', 'w') as f:
    f.write(code)
