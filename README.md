# PriceOptima AI — Dynamic Pricing Engine

> Enterprise-grade AI pricing intelligence platform built with Python, Flask, and Gradient Boosting ML.  
> **R² = 0.9984 · MAPE = 3.81% · Trained on 15,000 e-commerce records**

---

## What is this project?

PriceOptima AI is a **machine learning web application** that predicts the optimal selling price for e-commerce products in real time. Instead of setting prices manually, the AI engine considers demand, stock levels, competitor pricing, seasonality, ratings, and more — and outputs the best price to maximize revenue.

This project demonstrates: Python ML pipeline · Flask REST API · Interactive frontend · Deployment-ready architecture.

---

## Project Structure

```
PriceOptima/
├── app.py                  # Flask backend (API server)
├── generate_and_train.py   # Data generation + ML training pipeline
├── requirements.txt        # Python dependencies
├── Procfile               # Deployment config (Heroku/Render)
├── .gitignore
├── model/
│   ├── ecommerce_data.csv  # Generated dataset (15,000 rows)
│   ├── pricing_model.pkl   # Trained ML model (binary)
│   ├── scaler.pkl          # Feature scaler (binary)
│   └── metrics.json        # Model performance stats
└── templates/
    └── index.html          # Frontend dashboard
```

---

## Quick Start (Local)

```bash
# 1. Clone and enter project
git clone https://github.com/YOUR_USERNAME/PriceOptima.git
cd PriceOptima

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate dataset + train model (~60 seconds)
python generate_and_train.py

# 5. Run the app
python app.py

# 6. Open browser
# http://127.0.0.1:5000
```

---

## API Endpoints

| Method | Endpoint    | Description                         |
|--------|-------------|-------------------------------------|
| GET    | `/`         | Main dashboard UI                   |
| POST   | `/predict`  | Single product price prediction     |
| POST   | `/batch`    | Multiple products prediction        |
| GET    | `/metrics`  | Model performance metrics           |
| GET    | `/health`   | Server health check                 |

### Example API Call

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "category": "Electronics",
    "base_price": 500,
    "demand_score": 80,
    "competitor_price": 470,
    "discount_pct": 0.05,
    "stock_level": 25,
    "season": "Winter",
    "day_of_week": 6,
    "rating": 4.5,
    "num_reviews": 1200,
    "is_weekend": 1
  }'
```

---

## Deploy to Render (Free Hosting)

1. Push code to GitHub (see below)
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Set:
   - **Build Command:** `pip install -r requirements.txt && python generate_and_train.py`
   - **Start Command:** `gunicorn app:app`
5. Click Deploy → get public URL in ~3 minutes!

---

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: PriceOptima AI v1.0"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/PriceOptima.git
git push -u origin main
```

---

## ML Model Details

- **Algorithm:** Gradient Boosting Regressor (scikit-learn)
- **Features:** 11 (category, base price, demand score, competitor price, discount, stock level, season, day of week, rating, reviews, is weekend)
- **Target:** Dynamic optimal price
- **Train/Test Split:** 80/20
- **Performance:** R² = 0.9984, MAE = $11.43, MAPE = 3.81%

---

## Why Gradient Boosting?

Gradient Boosting builds an ensemble of decision trees where each tree corrects the errors of the previous one. It handles:
- Non-linear relationships (demand vs price is not a straight line)
- Mixed feature types (numbers + categories)
- Outliers better than linear regression
- No need for feature engineering — it finds patterns automatically

---

*Built as a final-year Computer Science project demonstrating end-to-end ML system design.*
