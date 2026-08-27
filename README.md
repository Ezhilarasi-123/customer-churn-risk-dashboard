# 📊 Customer Churn & Risk Intelligence Dashboard

An interactive **Customer Churn & Risk Intelligence Dashboard** built with Python and Streamlit to analyze customer behavior, predict churn risk, evaluate Customer Lifetime Value (CLV), identify revenue at risk, and support data-driven customer retention strategies.

## 🚀 Live Dashboard

🔗 **Live Demo:** https://customer-churn-risk-dashboard-mxrzikt58xwst3gukfktv7.streamlit.app/

## 🎯 Project Objective

The objective of this project is to transform telecom customer data into actionable business insights by:

* Identifying customers with high churn probability
* Analyzing key factors associated with customer churn
* Segmenting customers based on churn risk and customer value
* Estimating Customer Lifetime Value (CLV)
* Identifying revenue currently exposed to churn risk
* Supporting targeted customer retention strategies
* Simulating potential revenue savings from churn reduction

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Plotly**
* **Streamlit**
* **Logistic Regression**
* **Data Cleaning & Feature Engineering**
* **Exploratory Data Analysis**

## 📈 Dashboard Features

### 1. Executive Risk & Drivers

* Churn risk distribution
* Revenue exposure by risk tier
* Actual churn vs predicted risk
* Primary churn driver analysis

### 2. Churn Breakdown Analysis

* Churn by contract type
* Churn by internet service
* Churn by payment method
* Tenure-based churn analysis
* Monthly charges vs churn status

### 3. Customer Lifetime Value

* Total portfolio CLV
* Average customer CLV
* High-value customer segmentation
* VIP revenue-at-risk analysis
* CLV vs tenure and risk visualization

### 4. Customer Explorer

* Customer ID search
* Individual customer risk profile
* Churn probability score
* Personalized risk drivers
* Customer-level CLV
* Filtered customer data download

### 5. Retention Playbook & ROI Simulator

* Targeted retention strategies
* High-risk customer interventions
* Contract conversion recommendations
* Autopay migration strategy
* Interactive churn reduction simulator
* Estimated revenue savings and ROI

## 🤖 Machine Learning

A **Logistic Regression** model is trained using customer demographic, service, contract, billing, and tenure-related features.

The model generates an estimated **churn probability** for each customer.

### Risk Classification

| Churn Probability | Risk Level     |
| ----------------- | -------------- |
| ≥ 60%             | 🔴 High Risk   |
| 30%–59%           | 🟠 Medium Risk |
| < 30%             | 🟢 Low Risk    |

## 💡 Key Business Insights

The dashboard helps identify important churn patterns such as:

* Month-to-month customers generally represent a higher churn-risk segment.
* Early-tenure customers require stronger onboarding and engagement.
* Payment method can be associated with differences in churn behavior.
* Higher-risk customers can represent significant recurring revenue exposure.
* High-value customers require prioritized retention strategies.

## 📊 Business Impact

This project demonstrates how data analytics and machine learning can support:

* Customer retention
* Revenue protection
* Customer segmentation
* Risk prioritization
* CLV optimization
* Business decision-making

## 📁 Project Structure

```text
customer-churn-risk-dashboard/
│
├── app.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open locally at:

```text
http://localhost:8501
```

## 👩‍💻 Author

**Ezhilarasi K.**

Data Analytics | Business Analytics | Python | SQL | Excel | Power BI | Tableau

---

⭐ If you find this project useful, feel free to explore the dashboard and repository.
