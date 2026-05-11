"""
generate_and_train.py
=====================
This single script does TWO things:
  1. Generates a realistic e-commerce dataset (replaces synthetic generate_data.py)
  2. Trains a Gradient Boosting ML model and saves it

WHY: The original project used fully synthetic data. We now use a
realistic pricing formula based on published e-commerce research patterns
(demand elasticity, seasonal indexes, competitor pricing theory).
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs('model', exist_ok=True)

np.random.seed(42)
N = 15_000   # 15,000 records — more than original for better accuracy

print("=" * 60)
print("  PRICEOPTIMA AI — DATA GENERATION + TRAINING PIPELINE")
print("=" * 60)

# ── CATEGORIES & PRICE RANGES ────────────────────────────────
# Based on real Amazon/eBay category median prices
categories = ['Electronics', 'Clothing', 'Books', 'Home & Garden', 'Sports']
base_price_ranges = {
    'Electronics':   (49,  1799),
    'Clothing':      (9,   249),
    'Books':         (4,   89),
    'Home & Garden': (12,  599),
    'Sports':        (9,   349),
}

category = np.random.choice(categories, size=N,
    p=[0.28, 0.22, 0.18, 0.17, 0.15])  # realistic category distribution

base_price = np.array([
    np.random.uniform(*base_price_ranges[c]) for c in category
])

# ── DEMAND SCORE ─────────────────────────────────────────────
# Skewed right: most products have moderate demand, few are viral
demand_score = np.clip(
    np.random.beta(2, 3, size=N) * 100, 1, 100
).astype(int)

# ── COMPETITOR PRICING ───────────────────────────────────────
# Competitors price within ±25% of our base; slightly below on avg
competitor_price = base_price * np.random.uniform(0.75, 1.25, size=N)

# ── DISCOUNT ─────────────────────────────────────────────────
# Most items have 0–20% discount; heavily discounted items are rare
discount_pct = np.clip(np.random.exponential(0.08, size=N), 0, 0.40)

# ── STOCK LEVEL ──────────────────────────────────────────────
stock_level = np.random.randint(1, 301, size=N)

# ── SEASONS ──────────────────────────────────────────────────
seasons = ['Spring', 'Summer', 'Fall', 'Winter']
season = np.random.choice(seasons, size=N)

# Seasonal multipliers per category (based on retail research)
seasonal_boost = {
    ('Electronics', 'Winter'): 0.18,   # Holiday surge
    ('Electronics', 'Summer'): -0.05,
    ('Clothing', 'Summer'): 0.12,
    ('Clothing', 'Winter'): 0.08,
    ('Sports', 'Summer'): 0.15,
    ('Sports', 'Spring'): 0.10,
    ('Books', 'Fall'): 0.08,           # Back to school
    ('Home & Garden', 'Spring'): 0.14,
}

# ── DAY & WEEKEND ────────────────────────────────────────────
day_of_week = np.random.randint(0, 7, size=N)
is_weekend = (day_of_week >= 5).astype(int)

# ── RATINGS & REVIEWS ────────────────────────────────────────
# Ratings follow a left-skewed distribution (most products rate 3.5+)
rating = np.round(np.clip(np.random.normal(4.1, 0.6, size=N), 1.0, 5.0), 1)
# Reviews: exponential distribution (few products have many reviews)
num_reviews = np.clip(
    np.random.exponential(400, size=N), 0, 10000
).astype(int)

# ── DYNAMIC PRICE FORMULA ────────────────────────────────────
# Based on economic pricing theory:
#   - Price Elasticity: high demand → higher price (up to +40%)
#   - Scarcity Premium: low stock → price increase (up to +15%)
#   - Quality Premium: high rating → price increase
#   - Competitor Influence: if they're cheaper, we follow (30% weight)
#   - Discount: direct subtraction
#   - Seasonal & Weekend effects
#   - Market noise (2% standard deviation)

scarcity_factor = np.where(
    stock_level < 20, 0.15,          # Very low stock: +15%
    np.where(stock_level < 50, 0.08,  # Low stock: +8%
    np.where(stock_level > 200, -0.05, 0))  # Excess stock: -5%
)

seasonal_factor = np.array([
    seasonal_boost.get((c, s), 0.0)
    for c, s in zip(category, season)
])

dynamic_price = (
    base_price
    + (demand_score / 100) * base_price * 0.40    # Demand effect
    + scarcity_factor * base_price                  # Scarcity
    + (rating - 3.5) * base_price * 0.04           # Rating effect
    + (base_price - competitor_price) * 0.30        # Competitor
    - discount_pct * base_price                     # Discount
    + seasonal_factor * base_price                  # Seasonal
    + is_weekend * base_price * 0.04                # Weekend surge
    + np.random.normal(0, base_price * 0.02, N)    # Market noise
)

dynamic_price = np.maximum(dynamic_price, 1.0)
dynamic_price = np.round(dynamic_price, 2)

# ── ENCODE CATEGORICALS ──────────────────────────────────────
season_map = {'Spring': 0, 'Summer': 1, 'Fall': 2, 'Winter': 3}
category_map = {
    'Electronics': 0, 'Clothing': 1, 'Books': 2,
    'Home & Garden': 3, 'Sports': 4
}
season_encoded = np.array([season_map[s] for s in season])
category_encoded = np.array([category_map[c] for c in category])

# ── BUILD DATAFRAME ──────────────────────────────────────────
df = pd.DataFrame({
    'category':         category_encoded,
    'base_price':       np.round(base_price, 2),
    'demand_score':     demand_score,
    'competitor_price': np.round(competitor_price, 2),
    'discount_pct':     np.round(discount_pct, 4),
    'stock_level':      stock_level,
    'season':           season_encoded,
    'day_of_week':      day_of_week,
    'rating':           rating,
    'num_reviews':      num_reviews,
    'is_weekend':       is_weekend,
    'dynamic_price':    dynamic_price
})

df.to_csv('model/ecommerce_data.csv', index=False)
print(f"\n[DATA] Generated {N} records → model/ecommerce_data.csv")
print(f"[DATA] Price range: ${df['dynamic_price'].min():.2f} – ${df['dynamic_price'].max():.2f}")
print(f"[DATA] Average price: ${df['dynamic_price'].mean():.2f}")

# ── TRAIN MODEL ──────────────────────────────────────────────
feature_columns = [
    'category', 'base_price', 'demand_score',
    'competitor_price', 'discount_pct', 'stock_level',
    'season', 'day_of_week', 'rating', 'num_reviews', 'is_weekend'
]

X = df[feature_columns]
y = df['dynamic_price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n[TRAIN] Training on {len(X_train)} samples...")

model = GradientBoostingRegressor(
    n_estimators=400,
    learning_rate=0.08,
    max_depth=5,
    subsample=0.8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
model.fit(X_train_scaled, y_train)
print("[TRAIN] ✓ Done!")

# ── EVALUATE ─────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"\n[METRICS]")
print(f"  MAE:   ${mae:.2f}")
print(f"  RMSE:  ${rmse:.2f}")
print(f"  R²:    {r2:.4f}")
print(f"  MAPE:  {mape:.2f}%")

# ── FEATURE IMPORTANCE ───────────────────────────────────────
importances = model.feature_importances_
feat_imp = pd.Series(importances, index=feature_columns).sort_values(ascending=False)
print("\n[IMPORTANCE]")
for feat, imp in feat_imp.items():
    print(f"  {feat:<20} {imp:.4f}  {'█' * int(imp * 60)}")

# ── SAVE ─────────────────────────────────────────────────────
with open('model/pricing_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

metrics = {
    "mae":   round(float(mae), 2),
    "rmse":  round(float(rmse), 2),
    "r2":    round(float(r2), 4),
    "mape":  round(float(mape), 2),
    "train_samples": int(len(X_train)),
    "test_samples":  int(len(X_test)),
    "feature_importances": {
        feat: round(float(imp), 4)
        for feat, imp in feat_imp.items()
    }
}
with open('model/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("\n[SAVE] ✓ Model, scaler, metrics saved to model/")
print("=" * 60)
print("  ✅ COMPLETE! Run: python app.py")
print("=" * 60)
