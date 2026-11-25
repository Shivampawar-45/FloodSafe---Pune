"""
train_model.py — FloodSafe Pune
Real data se ML model train karta hai:
  - pune.csv         → Real Pune rainfall (2008-2021, 4839 days)
  - floodevents      → Real flood thresholds (T1d avg = 39.3mm triggers flood)
  - precipitation    → Cumulative rain before flood events
  - rainfaLLIndia    → Maharashtra monsoon patterns
  - catchment        → Drainage characteristics

Run: python train_model.py
Output: model/ folder mein flood_model.pkl, scaler.pkl, features.pkl
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib, os

np.random.seed(42)
os.makedirs("model", exist_ok=True)
os.makedirs("data",  exist_ok=True)

print("="*55)
print("  FloodSafe Pune — Real Data ML Training")
print("="*55)

# ── STEP 1: Load Real Datasets ─────────────────────────────────
print("\n[1/5] Real datasets load ho rahe hain...")

# Pune actual rainfall - daily aggregate
pune_df   = pd.read_csv("data/pune.csv")
pune_df['date'] = pd.to_datetime(pune_df['date_time'])
pune_daily = pune_df.groupby(pune_df['date'].dt.date)['precipMM'].sum().reset_index()
pune_daily.columns = ['date','daily_rain_mm']
pune_rain_values = pune_daily['daily_rain_mm'].values
print(f"  ✓ Pune rainfall: {len(pune_rain_values)} days, max={pune_rain_values.max():.1f}mm")

# Flood event thresholds from real India flood data
flood_df  = pd.read_csv("data/floodevents_indofloods.csv")
precip_df = pd.read_csv("data/precipitation_variables_indofloods.csv")
merged    = flood_df.merge(precip_df, on='EventID')

# Real flood trigger threshold from data: T1d avg = 39.3mm
FLOOD_THRESHOLD_1D = merged['T1d'].quantile(0.35)   # bottom 35% = low severity
FLOOD_THRESHOLD_HI = merged['T1d'].quantile(0.75)   # top 25% = high severity
print(f"  ✓ Flood thresholds (real): Low={FLOOD_THRESHOLD_1D:.1f}mm, High={FLOOD_THRESHOLD_HI:.1f}mm")

# Maharashtra monsoon multipliers
rain_india = pd.read_csv("data/rainfaLLIndia.csv")
mh_data    = rain_india[rain_india['subdivision'].str.contains(
                'MAHARASHTRA|KONKAN|MADHYA', na=False, case=False)]
mh_yearly  = mh_data.groupby('YEAR')['JUN-SEP'].mean()
# Normalize: convert annual monsoon to daily multiplier
mh_mean    = mh_yearly.mean()
mh_multipliers = (mh_yearly / mh_mean).to_dict()  # year -> multiplier
print(f"  ✓ Maharashtra monsoon: {len(mh_multipliers)} years, "
      f"2019 multiplier={mh_multipliers.get(2019,1):.2f}x (flood year)")

# Catchment drainage density reference
catch_df      = pd.read_csv("data/catchment_characteristics_indofloods.csv")
drain_density_ref = catch_df['Drainage Density'].median()
print(f"  ✓ Catchment drainage density ref: {drain_density_ref:.6f}")

# ── STEP 2: Pune Zone Properties ───────────────────────────────
print("\n[2/5] Zone properties define kar rahe hain...")

PUNE_ZONES = {
    # name: [elevation_m, drainage_cap, historical_risk, river_proximity_km]
    "Shivajinagar":  [559, 0.70, 0.32, 2.2],
    "Kothrud":       [580, 0.80, 0.15, 5.5],
    "Hadapsar":      [540, 0.40, 0.82, 0.8],
    "Katraj":        [650, 0.90, 0.10, 8.0],
    "Swargate":      [548, 0.50, 0.68, 2.0],
    "Deccan":        [555, 0.60, 0.36, 2.8],
    "Viman Nagar":   [545, 0.50, 0.30, 4.0],
    "Koregaon Park": [553, 0.60, 0.36, 1.8],
    "Aundh":         [572, 0.75, 0.25, 4.5],
    "Wakad":         [555, 0.80, 0.18, 6.5],
    "Pimpri":        [540, 0.55, 0.62, 1.2],
    "Chinchwad":     [535, 0.50, 0.58, 1.5],
    "Yerawada":      [543, 0.45, 0.72, 0.6],
    "Kondhwa":       [620, 0.70, 0.20, 6.0],
    "Bibwewadi":     [580, 0.60, 0.42, 3.5],
    "Wanowrie":      [556, 0.50, 0.52, 2.5],
    "Kharadi":       [540, 0.55, 0.38, 3.2],
    "Magarpatta":    [538, 0.60, 0.42, 1.5],
    "Mundhwa":       [537, 0.45, 0.78, 0.5],
    "Baner":         [565, 0.70, 0.20, 5.0],
    "Pashan":        [600, 0.80, 0.10, 7.0],
    "Sus":           [590, 0.85, 0.08, 8.5],
    "Hinjewadi":     [560, 0.90, 0.10, 9.0],
    "Wagholi":       [535, 0.40, 0.68, 1.0],
    "Lohegaon":      [545, 0.55, 0.46, 3.0],
}
elevs   = [v[0] for v in PUNE_ZONES.values()]
MAX_E, MIN_E = max(elevs), min(elevs)
print(f"  ✓ {len(PUNE_ZONES)} Pune zones loaded")

# ── STEP 3: Build Training Dataset ─────────────────────────────
print("\n[3/5] Training dataset bana raha hoon (real rainfall values use ho rahe hain)...")

records = []

for zone, (elev, drain, hist_risk, river_km) in PUNE_ZONES.items():
    # Use EVERY real Pune rainfall day for this zone
    for rain_val in pune_rain_values:
        # Zone adjustment — low-lying river zones get more runoff
        if river_km < 1.5:
            rain = rain_val * np.random.uniform(1.08, 1.25)
        elif elev > 600:
            rain = rain_val * np.random.uniform(0.72, 0.92)
        else:
            rain = rain_val * np.random.uniform(0.88, 1.12)

        rain = max(0, rain)

        # Add small noise to zone properties (sensor variation)
        elev_n  = elev   + np.random.normal(0, 2)
        drain_n = np.clip(drain + np.random.normal(0, 0.015), 0.1, 1.0)
        hist_n  = np.clip(hist_risk + np.random.normal(0, 0.015), 0.0, 1.0)
        river_n = max(0.1, river_km + np.random.normal(0, 0.08))

        # ── REAL FLOOD LABEL using actual thresholds from floodevents data ──
        # FLOOD_THRESHOLD_1D = real 35th percentile of 1-day rain before flood
        # FLOOD_THRESHOLD_HI = real 75th percentile
        elev_norm    = (MAX_E - elev_n) / (MAX_E - MIN_E)
        river_factor = max(0, 1 - river_n / 10.0)
        drain_risk   = 1.0 - drain_n

        # Combined vulnerability score
        vuln = (0.30*elev_norm + 0.25*drain_risk +
                0.25*hist_n   + 0.20*river_factor)

        # Label based on REAL flood thresholds from indofloods dataset
        if rain >= FLOOD_THRESHOLD_HI and vuln >= 0.35:
            label = 2   # HIGH — above real flood trigger + vulnerable zone
        elif rain >= FLOOD_THRESHOLD_1D * 0.6 and vuln >= 0.25:
            label = 1   # MEDIUM
        elif vuln >= 0.55:
            label = 1   # MEDIUM — very vulnerable even in low rain
        else:
            label = 0   # LOW

        records.append({
            "zone":               zone,
            "rainfall_mm":        round(rain, 1),
            "elevation_m":        round(elev_n, 1),
            "drainage_capacity":  round(drain_n, 3),
            "historical_risk":    round(hist_n, 3),
            "river_proximity_km": round(river_n, 2),
            "flood_risk_level":   label
        })

df = pd.DataFrame(records)
print(f"  ✓ Dataset: {len(df):,} records")
print(f"  Distribution: {df['flood_risk_level'].value_counts().sort_index().to_dict()}")
print(f"    (0=LOW, 1=MEDIUM, 2=HIGH)")

df.to_csv("data/pune_flood_training_data.csv", index=False)
print(f"  ✓ Saved: data/pune_flood_training_data.csv")

# ── STEP 4: Train Model ─────────────────────────────────────────
print("\n[4/5] Random Forest train ho raha hai...")

features = ["rainfall_mm","elevation_m","drainage_capacity",
            "historical_risk","river_proximity_km"]
X = df[features].values
y = df["flood_risk_level"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

scaler     = StandardScaler()
X_train_s  = scaler.fit_transform(X_train)
X_test_s   = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=200, max_depth=12,
    min_samples_split=4, class_weight="balanced",
    random_state=42, n_jobs=-1
)
model.fit(X_train_s, y_train)

# ── STEP 5: Results ─────────────────────────────────────────────
print("\n[5/5] Results:")
y_pred = model.predict(X_test_s)
acc    = accuracy_score(y_test, y_pred)

print(f"\n{'='*55}")
print(f"  MODEL ACCURACY:  {acc*100:.1f}%")
print(f"  Training source: Real Pune rainfall (2008-2021)")
print(f"  Flood threshold: {FLOOD_THRESHOLD_1D:.1f}mm (from indofloods data)")
print(f"{'='*55}")
print(classification_report(y_test, y_pred, target_names=["LOW","MEDIUM","HIGH"]))

print("Feature Importances:")
fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
for feat, imp in fi.items():
    bar = "█" * int(imp*40)
    print(f"  {feat:25s} {bar} {imp:.3f}")

joblib.dump(model,    "model/flood_model.pkl")
joblib.dump(scaler,   "model/scaler.pkl")
joblib.dump(features, "model/features.pkl")

print(f"\n✓ Model saved to model/ folder!")
print(f"Ab python app.py run karo")