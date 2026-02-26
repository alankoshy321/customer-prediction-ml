# Customer Purchase Prediction (Will Customer Buy Again?)

End-to-end ML project to predict whether an existing customer will buy again, using Logistic Regression, Random Forest, and XGBoost, plus a Streamlit dashboard for business & ML insights.

## 1. Problem Definition

**Goal**: For each existing customer, predict the probability that they will **buy again in the next period** (e.g. 30/60/90 days, depending on your business definition).

**Why it matters (business view)**:
- **Retention focus**: Prioritize sales/marketing spend on customers most likely to buy again (upsell) or at risk of not returning.
- **Campaign design**: Create win-back campaigns for at‑risk but valuable customers.
- **Revenue forecasting**: Estimate future revenue from the current customer base.

Target variable (supervised learning):
- `will_buy_again` = 1 if the customer bought again in your target window, else 0.

## 2. Project Structure

```text
customer prediction ml/
├── data/
│   ├── raw/
│   │   └── customers_history.csv        # you put your raw labeled data here
│   └── scoring/
│       └── new_customers.csv           # optional: unlabeled data to score
├── models/
│   └── best_model.joblib               # best model pipeline (created by training)
├── reports/
│   └── metrics.json                    # model comparison + evaluation metrics
├── src/
│   ├── config.py
│   ├── data_prep.py
│   ├── train.py
│   └── predict.py
├── app.py                              # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 3. Expected Data Schema

Place your **historical labeled dataset** at:
- `data/raw/customers_history.csv`

Example columns (feel free to adapt via `src/config.py`):
- `customer_id` (string or int)
- `recency_days` (days since last purchase)
- `frequency_12m` (number of orders in last 12 months)
- `monetary_12m` (total revenue from customer in last 12 months)
- `avg_order_value`
- `tenure_months` (months since first purchase)
- `country`
- `channel` (e.g. online, retail)
- `segment` (e.g. SME, enterprise, consumer)
- `will_buy_again` (0/1 label)

## 4. Setup

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows
pip install -r requirements.txt
```

## 5. Training the Models

1. Put your labeled data in `data/raw/customers_history.csv`.
2. Adjust feature/column names in `src/config.py` if needed.
3. Run:

```bash
python -m src.train
```

This will:
- Split data into train/test.
- Train **Logistic Regression**, **Random Forest**, and **XGBoost** (each with preprocessing).
- Evaluate them using **ROC-AUC**, **precision**, **recall**, **F1**, and confusion matrix.
- Save the **best model** to `models/best_model.joblib`.
- Save metrics / comparison to `reports/metrics.json`.

## 6. Predicting on New Customers

Prepare a `data/scoring/new_customers.csv` with the **same feature columns** as the training data (but without `will_buy_again`).

Run:

```bash
python -m src.predict
```

This will:
- Load the best model from `models/best_model.joblib`.
- Score each customer with a probability of buying again.
- Save a file `data/scoring/new_customers_scored.csv` with:
  - all input columns
  - `p_will_buy_again` (probability 0–1)
  - `buy_again_flag` (1/0 based on a default threshold of 0.5)

## 7. Streamlit Dashboard

Start the dashboard:

```bash
streamlit run app.py
```

The app will:
- Load `reports/metrics.json` and show **model comparison** and test-set KPIs.
- Load `data/scoring/new_customers_scored.csv` (if present) and show:
  - Distribution of predicted probabilities.
  - Suggested **segments** (e.g. High / Medium / Low chance to buy again).
  - Simple views by country / segment / channel.
- Allow **manual input** of a single customer profile to get an instant prediction.

## 8. Power BI (Optional)

If you prefer Power BI:
- Use the output `data/scoring/new_customers_scored.csv` as a **data source**.
- Build visuals for:
  - Probability distribution.
  - Predicted revenue by segment.
  - Retention funnel (e.g. total customers → high‑probability repeaters).

This way, the **Python pipeline** handles ML, while **Power BI** handles rich business dashboards.

