"""
flood_detection.py — FloodSafe Pune
Uses trained Random Forest model (92.6% accuracy) to predict flood risk.
"""
import numpy as np, joblib, os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
model    = joblib.load(os.path.join(MODEL_DIR, "flood_model.pkl"))
scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

PUNE_ZONES = {
    "Shivajinagar":  {"elevation_m":559,"drainage_capacity":0.70,"historical_risk":0.32,"river_proximity_km":2.2},
    "Kothrud":       {"elevation_m":580,"drainage_capacity":0.80,"historical_risk":0.15,"river_proximity_km":5.5},
    "Hadapsar":      {"elevation_m":540,"drainage_capacity":0.40,"historical_risk":0.82,"river_proximity_km":0.8},
    "Katraj":        {"elevation_m":650,"drainage_capacity":0.90,"historical_risk":0.10,"river_proximity_km":8.0},
    "Swargate":      {"elevation_m":548,"drainage_capacity":0.50,"historical_risk":0.68,"river_proximity_km":2.0},
    "Deccan":        {"elevation_m":555,"drainage_capacity":0.60,"historical_risk":0.36,"river_proximity_km":2.8},
    "Viman Nagar":   {"elevation_m":545,"drainage_capacity":0.50,"historical_risk":0.30,"river_proximity_km":4.0},
    "Koregaon Park": {"elevation_m":553,"drainage_capacity":0.60,"historical_risk":0.36,"river_proximity_km":1.8},
    "Aundh":         {"elevation_m":572,"drainage_capacity":0.75,"historical_risk":0.25,"river_proximity_km":4.5},
    "Wakad":         {"elevation_m":555,"drainage_capacity":0.80,"historical_risk":0.18,"river_proximity_km":6.5},
    "Pimpri":        {"elevation_m":540,"drainage_capacity":0.55,"historical_risk":0.62,"river_proximity_km":1.2},
    "Chinchwad":     {"elevation_m":535,"drainage_capacity":0.50,"historical_risk":0.58,"river_proximity_km":1.5},
    "Yerawada":      {"elevation_m":543,"drainage_capacity":0.45,"historical_risk":0.72,"river_proximity_km":0.6},
    "Kondhwa":       {"elevation_m":620,"drainage_capacity":0.70,"historical_risk":0.20,"river_proximity_km":6.0},
    "Bibwewadi":     {"elevation_m":580,"drainage_capacity":0.60,"historical_risk":0.42,"river_proximity_km":3.5},
    "Wanowrie":      {"elevation_m":556,"drainage_capacity":0.50,"historical_risk":0.52,"river_proximity_km":2.5},
    "Kharadi":       {"elevation_m":540,"drainage_capacity":0.55,"historical_risk":0.38,"river_proximity_km":3.2},
    "Magarpatta":    {"elevation_m":538,"drainage_capacity":0.60,"historical_risk":0.42,"river_proximity_km":1.5},
    "Mundhwa":       {"elevation_m":537,"drainage_capacity":0.45,"historical_risk":0.78,"river_proximity_km":0.5},
    "Baner":         {"elevation_m":565,"drainage_capacity":0.70,"historical_risk":0.20,"river_proximity_km":5.0},
    "Pashan":        {"elevation_m":600,"drainage_capacity":0.80,"historical_risk":0.10,"river_proximity_km":7.0},
    "Sus":           {"elevation_m":590,"drainage_capacity":0.85,"historical_risk":0.08,"river_proximity_km":8.5},
    "Hinjewadi":     {"elevation_m":560,"drainage_capacity":0.90,"historical_risk":0.10,"river_proximity_km":9.0},
    "Wagholi":       {"elevation_m":535,"drainage_capacity":0.40,"historical_risk":0.68,"river_proximity_km":1.0},
    "Lohegaon":      {"elevation_m":545,"drainage_capacity":0.55,"historical_risk":0.46,"river_proximity_km":3.0},
}
RISK_LABELS = {0:"LOW", 1:"MEDIUM", 2:"HIGH"}

def predict_flood_risks(rainfall_mm: float) -> dict:
    results = {}
    for zone, props in PUNE_ZONES.items():
        X = np.array([[rainfall_mm, props["elevation_m"], props["drainage_capacity"],
                       props["historical_risk"], props["river_proximity_km"]]])
        X_s = scaler.transform(X)
        label = int(model.predict(X_s)[0])
        proba = model.predict_proba(X_s)[0]
        score = round(float(min(1.0, proba[1]*0.5 + proba[2]*1.0)), 4)
        results[zone] = {"score":score,"level":RISK_LABELS[label],"label":label,
                         "proba":{"LOW":round(float(proba[0]),3),"MEDIUM":round(float(proba[1]),3),"HIGH":round(float(proba[2]),3)}}
    return results

def get_risk_level(score): return "HIGH" if score>=0.65 else "MEDIUM" if score>=0.40 else "LOW"

if __name__ == "__main__":
    risks = predict_flood_risks(65)
    for z,r in sorted(risks.items(), key=lambda x:-x[1]["score"]):
        print(f"  {z:18s} {r['score']:.3f} — {r['level']}")