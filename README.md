# 🚦 Flipkart Gridlock Hackathon 2.0 — Traffic Demand Prediction

> **Competition:** Flipkart Gridlock Hackathon 2.0  
> **Task:** Predict normalised traffic demand (continuous, [0, 1]) for road segments  
> **Metric:** `score = max(0, 100 × R²(actual, predicted))`

---

## 📋 Problem Statement

Cities worldwide are increasingly turning to AI-powered solutions to tackle traffic congestion. This challenge asks participants to design a system that provides insights into passenger travel patterns, booking behavior, and trip cancellations — and ultimately **predicts traffic demand** across road segments using geospatial, temporal, and road-type features.

---

## 📁 Dataset

| File | Shape | Description |
|---|---|---|
| `train.csv` | 77,299 × 11 | Training set with demand labels |
| `test.csv` | 41,778 × 10 | Test set (no demand column) |
| `sample_submission.csv` | 5 × 2 | Submission format reference |

### Column Descriptions

| Column | Description |
|---|---|
| `Index` | Unique identifier for each data point |
| `geohash` | Geographic encoding of a location |
| `day` | Day the record was captured |
| `timestamp` | HH:MM timestamp of the record |
| `RoadType` | Type of road at the location (e.g., Highway, Local) |
| `NumberofLanes` | Number of lanes at the location |
| `LargeVehicles` | Whether large vehicles are permitted (Allowed / Not Allowed) |
| `Landmarks` | Whether landmarks are present nearby |
| `Temperature` | Temperature at the location |
| `Weather` | Weather condition at the location |
| `demand` | *(Target)* Normalised traffic demand ∈ [0, 1] |

---

## 🔑 Key EDA Findings

- **Missing values** only in `RoadType`, `Temperature`, and `Weather` — handled via mode/median imputation.
- **High cardinality** in categorical columns (especially `geohash`) — CatBoost handles these natively without one-hot encoding.
- **Dominant demand drivers:**
  - `RoadType = Highway` + `LargeVehicles = Allowed` accounts for almost all records with `demand > 0.5`.
  - `RoadType × NumberofLanes` interaction is the single most predictive feature combination.
- **Weather** exhibits near-zero signal on demand.
- **Temporal peaks:** Demand peaks between slots 10–13 (mid-morning) and dips from 17–20 (evening). Confirmed via 96-slot timeslot analysis.
- **Target distribution:** Right-skewed; log-transform does not reduce skewness — raw target used as-is.

---

## ⚙️ Feature Engineering

### Temporal Features (from `timestamp`)
- `hour`, `minute` — raw time components
- `time_slot` — 15-minute slot index in [0, 95]
- Period flags: `is_night`, `is_morning_peak`, `is_midday_peak`, `is_afternoon`, `is_low_demand`, `is_late_night`, `is_peak`
- Cyclical encodings: `slot_sin = sin(2π × time_slot / 96)`, `slot_cos = cos(2π × time_slot / 96)`

### Geospatial Features (from `geohash`)
- `lat`, `lon` — decoded coordinates via `pygeohash`
- `geo5` — 5-character geohash prefix (56 unique sub-zones)
- `geo4` — 4-character geohash prefix (6 coarser zones)

### Smoothed Target Encoding Aggregates
Leak-free aggregates computed **within each fold** using Bayesian smoothing:

| Aggregate Name | Group Keys | Smoothing k |
|---|---|---|
| `geo_slot` | `geohash`, `time_slot` | 5 |
| `geo5_slot` | `geo5`, `time_slot` | 20 |
| `geo_road` | `geohash`, `RoadType` | 20 |
| `geo5_weather` | `geo5`, `Weather` | 50 |
| `geo4_weather` | `geo4`, `Weather` | 50 |

Each aggregate produces `_mean`, `_std`, and `_median` variants. Missing values are filled with the global median of the training fold.

---

## 🧠 Model

**CatBoost Regressor** with 5-fold cross-validation.

### Why CatBoost?
- Native handling of high-cardinality categorical features (no one-hot encoding needed)
- Robust to missing values
- Competitive with tree ensembles on tabular data

### Hyperparameters (tuned via Optuna — 30 trials × 3 folds)
```
iterations:       [500, 3000]
learning_rate:    log-uniform [0.01, 0.1]
depth:            [4, 8]
l2_leaf_reg:      [1, 15]
min_data_in_leaf: [5, 50]
loss_function:    RMSE
eval_metric:      R²
early_stopping:   100 rounds
```

### Training Pipeline
1. Split into 5 folds (`KFold`, shuffled, `random_state=42`)
2. For each fold: compute smoothed target-encoding aggregates on training split only
3. Propagate aggregates to validation/test splits; fill unseen groups with global median
4. Train CatBoost with early stopping on the validation fold
5. Average test predictions across all 5 folds
6. Clip final predictions to [0, 1]

---

## 📊 Error Analysis

Post-training OOF residuals are analysed across:
- **RoadType** — checks for systematic bias (mean signed error near zero = unbiased)
- **Timeslot** — MSE plotted across all 96 daily slots
- **Geohash** — identifies worst-performing geographic zones
- **Demand bucket** — MSE broken down by demand range [0–0.1], [0.1–0.3], [0.3–0.6], [0.6–1.0]

---

## 📦 Dependencies

```
catboost
lightgbm
optuna
pygeohash
folium
scikit-learn
pandas
numpy
matplotlib
seaborn
```

Install on Kaggle:
```bash
pip install pygeohash folium -q
```

---

## 🚀 Reproducing the Submission

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` under `/kaggle/input/datasets/azureruby/flipkart/dataset/`
2. Run all cells in `FlipkartDemand_Cleaned.ipynb` top to bottom
3. The final submission file `Final-after-optuna.csv` will be written to the working directory

**Submission format:**

| Index | demand |
|---|---|
| `<int>` | `<float in [0,1]>` |

---

## 📂 Repository Structure

```
├── FlipkartDemand_Cleaned.ipynb   # Main notebook (EDA → FE → Training → Submission)
├── report.pdf                     # Project report
├── requirements.txt               # Python dependencies
├── data/
│   ├── train.csv                  # Training set (77,299 × 11)
│   ├── test.csv                   # Test set (41,778 × 10)
│   └── sample_submission.csv      # Submission format reference (5 × 2)
└── README.md                      # This file
```

---

## 🏆 Evaluation

```python
score = max(0, 100 * metrics.r2_score(actual, predicted))
```

Maximum score: **100**
