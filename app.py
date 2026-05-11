"""
app.py — PriceOptima AI Backend
================================
This is the Flask web server (backend). It sits between the browser (frontend)
and the ML model. Think of it like a waiter in a restaurant:
  • Customer (browser) sends an order (HTTP request with product data)
  • Waiter (Flask) passes it to the kitchen (ML model)
  • Kitchen returns the price prediction
  • Waiter delivers it back to the customer (JSON response)

Flask routes defined here:
  GET  /           → serves the HTML dashboard
  POST /predict    → single product price prediction
  POST /batch      → multiple products at once
  GET  /metrics    → model performance stats
  GET  /health     → server health check
"""

from flask import Flask, request, jsonify, render_template
import pickle
import json
import numpy as np
import os

app = Flask(__name__)

# ── Load ML artifacts once at startup (not on every request) ──
print("[BOOT] Loading model artifacts...")

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

with open(os.path.join(MODEL_DIR, 'pricing_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'metrics.json'), 'r') as f:
    metrics = json.load(f)

print("[BOOT] ✓ All artifacts loaded successfully")

# ── Category & Season encodings (must match training) ─────────
CATEGORY_MAP = {
    'Electronics': 0, 'Clothing': 1, 'Books': 2,
    'Home & Garden': 3, 'Sports': 4
}
SEASON_MAP = {'Spring': 0, 'Summer': 1, 'Fall': 2, 'Winter': 3}

FEATURE_ORDER = [
    'category', 'base_price', 'demand_score',
    'competitor_price', 'discount_pct', 'stock_level',
    'season', 'day_of_week', 'rating', 'num_reviews', 'is_weekend'
]


def build_features(data: dict) -> np.ndarray:
    """
    Convert a dict of product fields → scaled numpy array for model.
    Returns shape (1, 11) — one sample, eleven features.
    """
    cat  = CATEGORY_MAP.get(data.get('category', 'Electronics'), 0)
    seas = SEASON_MAP.get(data.get('season', 'Summer'), 1)

    raw = np.array([[
        cat,
        float(data.get('base_price', 100)),
        int(data.get('demand_score', 50)),
        float(data.get('competitor_price', 100)),
        float(data.get('discount_pct', 0)),
        int(data.get('stock_level', 100)),
        seas,
        int(data.get('day_of_week', 0)),
        float(data.get('rating', 4.0)),
        int(data.get('num_reviews', 100)),
        int(data.get('is_weekend', 0)),
    ]])
    return scaler.transform(raw)   # Apply same scaling as training


def price_insights(predicted: float, base: float, competitor: float) -> dict:
    """
    Given predicted, base, and competitor prices, return business insights:
    strategy label, price change %, competitor gap, recommendation.
    """
    pct_change    = ((predicted - base) / base) * 100
    vs_competitor = predicted - competitor
    margin        = ((predicted - base * 0.6) / predicted) * 100  # assume 60% COGS

    if pct_change > 15:
        strategy, color, icon = "Demand Surge Pricing",  "#ef4444", "🔴"
        tip = "High demand detected — capitalize with premium pricing."
    elif pct_change > 5:
        strategy, color, icon = "Above Market Rate",    "#f97316", "🟠"
        tip = "Slight demand premium — monitor competitor reactions."
    elif pct_change >= -5:
        strategy, color, icon = "Competitive Pricing",  "#22c55e", "🟢"
        tip = "Optimal balance between volume and margin."
    elif pct_change >= -15:
        strategy, color, icon = "Penetration Pricing",  "#3b82f6", "🔵"
        tip = "Below market — good for market share, watch margins."
    else:
        strategy, color, icon = "Clearance Mode",       "#8b5cf6", "🟣"
        tip = "Heavy discount — consider restoring base price soon."

    return {
        "strategy":       strategy,
        "strategy_color": color,
        "strategy_icon":  icon,
        "tip":            tip,
        "price_change_pct": round(pct_change, 1),
        "vs_competitor":    round(vs_competitor, 2),
        "est_margin_pct":   round(margin, 1),
    }


# ── ROUTES ────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main dashboard page."""
    return render_template('index.html')


@app.route('/health')
def health():
    """Simple health-check — used by deployment platforms."""
    return jsonify({"status": "ok", "model": "GradientBoostingRegressor"})


@app.route('/metrics')
def get_metrics():
    """Return model performance metrics (R², MAE, RMSE, MAPE, importances)."""
    return jsonify(metrics)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Single product price prediction.

    Request body (JSON):
      { "category": "Electronics", "base_price": 500,
        "demand_score": 75, "competitor_price": 480,
        "discount_pct": 0.10, "stock_level": 30,
        "season": "Winter", "day_of_week": 6,
        "rating": 4.5, "num_reviews": 1200, "is_weekend": 1 }

    Response (JSON):
      { "success": true, "predicted_price": 523.50,
        "strategy": "Above Market Rate", ... }
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No JSON body received"}), 400

        scaled = build_features(data)
        predicted = round(float(model.predict(scaled)[0]), 2)

        base       = float(data.get('base_price', 100))
        competitor = float(data.get('competitor_price', 100))
        insights   = price_insights(predicted, base, competitor)

        return jsonify({
            "success":         True,
            "predicted_price": predicted,
            "base_price":      base,
            **insights,
            "inputs": {
                "category":     data.get('category'),
                "demand_score": data.get('demand_score'),
                "stock_level":  data.get('stock_level'),
                "season":       data.get('season'),
                "rating":       data.get('rating'),
            }
        })

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route('/batch', methods=['POST'])
def batch_predict():
    """
    Predict prices for multiple products at once.
    Request: { "products": [ {...}, {...}, ... ] }
    Response: { "success": true, "results": [ {...}, ... ] }
    """
    try:
        data     = request.get_json(force=True)
        products = data.get('products', [])
        results  = []

        for p in products:
            scaled    = build_features(p)
            predicted = round(float(model.predict(scaled)[0]), 2)
            base      = float(p.get('base_price', 100))
            comp      = float(p.get('competitor_price', 100))
            insights  = price_insights(predicted, base, comp)
            results.append({
                "category":        p.get('category', 'Unknown'),
                "base_price":      base,
                "predicted_price": predicted,
                **insights,
            })

        return jsonify({"success": True, "results": results, "count": len(results)})

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  🚀 PriceOptima AI — Starting Server")
    print("  🌐 Open: http://127.0.0.1:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
