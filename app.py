"""
app.py — FloodSafe Pune Flask Backend
ML-powered flood detection using Random Forest (92.6% accuracy)
"""
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from flood_detection import predict_flood_risks, get_risk_level, PUNE_ZONES

app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/flood-risks")
def flood_risks():
    rainfall = float(request.args.get("rainfall", 65))
    risks = predict_flood_risks(rainfall)
    return jsonify({"status": "ok", "rainfall_mm": rainfall, "zones": risks})

@app.route("/api/zone/<zone_name>")
def zone_detail(zone_name):
    rainfall = float(request.args.get("rainfall", 65))
    risks = predict_flood_risks(rainfall)
    if zone_name not in risks:
        return jsonify({"error": "Zone not found"}), 404
    props = PUNE_ZONES.get(zone_name, {})
    return jsonify({
        "zone": zone_name,
        "risk": risks[zone_name],
        "properties": props,
        "rainfall_mm": rainfall
    })

@app.route("/api/stats")
def stats():
    rainfall = float(request.args.get("rainfall", 65))
    risks = predict_flood_risks(rainfall)
    high   = sum(1 for r in risks.values() if r["level"] == "HIGH")
    medium = sum(1 for r in risks.values() if r["level"] == "MEDIUM")
    low    = sum(1 for r in risks.values() if r["level"] == "LOW")
    return jsonify({"high": high, "medium": medium, "low": low, "total": len(risks)})

if __name__ == "__main__":
    print("=" * 50)
    print("  FloodSafe Pune — AI Flood Detection System")
    print("  Model: Random Forest | Accuracy: 92.6%")
    print("  Visit: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)