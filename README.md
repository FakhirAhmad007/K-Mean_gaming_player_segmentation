# K-Means Gaming Player Segmentation

Unsupervised machine learning pipeline that discovers natural player archetypes in online competitive gaming data — using K-Means clustering across behavioral and monetisation features.
---

## Overview

This project builds a complete unsupervised ML pipeline on a synthetic dataset of 300 online gaming players. The goal is to segment players into meaningful behavioral profiles with zero prior labels using K-Means clustering on four features covering engagement, skill, spending, and social behavior.

The model successfully recovers **3 distinct archetypes**:

| Cluster | Archetype | Key Traits |
|---------|-----------|------------|
| 0 | 🐋 Whales | Moderate hours, high spend (~$142/mo), highly social |
| 1 | 😌 Casuals | Low hours, minimal spend (~$6/mo), low engagement |
| 2 | ⚔️ Grinders | High hours (~30/wk), best KD ratio, low spend, solo-focused |

---

## Project Structure

```
├── generate_dataset.py        #Synthetic data generation (3 Gaussian clusters + noise)
├── kmeans_pipeline.py         #Full pipeline: scale → sweep K → fit → predict → export
├── visualizations.py          #All 4 visualizations from saved model objects
├── cluster_scatter.py         #Standalone: cluster scatter plot
├── silhouette_plot.py         #Standalone: silhouette analysis plot
├── my_dataset.csv             #Raw generated dataset (300 rows × 4 features)
├── my_dataset_clustered.csv   #Dataset with cluster labels appended
├── model_objects.pkl          #Serialized KMeans model, scaler, and data
└── REPORT.md                  #Full write-up covering methodology and findings
```

---

## Dataset

Synthetically generated in `generate_dataset.py` using three Gaussian distributions (100 points each) with added noise to simulate real-world boundary overlap.

| Feature | Description | Range |
|---------|-------------|-------|
| `hours_per_week` | Average weekly playtime | 0.5 – 45 hrs |
| `kd_ratio` | Kill-to-death ratio (skill proxy) | 0.1 – 6.0 |
| `monthly_spend_usd` | In-game purchases per month | $0 – $250 |
| `social_score` | Team/party play index | 0 – 100 |

---

## Pipeline
1. **Scale** — `StandardScaler` normalizes all features to zero mean and unit variance. Without this, `monthly_spend_usd` dominates distances by ~116× over `kd_ratio`.
2. **Sweep K (2–10)** — inertia and silhouette score computed for each K to find the optimal number of clusters.
3. **Fit final model** — K=3 chosen based on elbow curve and silhouette peak (0.590).
4. **Predict** — new hand-crafted players are classified using the fitted model and scaler.
5. **Export** — model, scaler, and labeled data saved to `model_objects.pkl` and `my_dataset_clustered.csv`.

---

## Results

| K | Inertia | Silhouette |
|---|---------|------------|
| 2 | 604.53 | 0.484 |
| **3** | **259.40** | **0.590** ✅ |
| 4 | 226.60 | 0.486 |
| 5+ | ↓ | ↓ |

Both diagnostics agree on **K = 3**. Scaling improved silhouette from 0.559 → 0.590 and produced meaningfully cleaner cluster boundaries.
---

## How to Run

```bash
pip install numpy pandas matplotlib scikit-learn

python generate_dataset.py   # generate the dataset
python kmeans_pipeline.py    # run the full pipeline
python visualizations.py     # produce all plots
```

---

## License
MIT