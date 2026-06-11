Predictive Modeling and Risk Scoring for Bank Customer Churn

Project Overview
This project builds predictive models and risk scoring systems to identify customers likely to churn across 10,000 European banking customers from France, Germany, and Spain. It combines machine learning with interactive analytics to help banks proactively retain high-risk customers.

Live Dashboard
https://predictive-modeling-and-risk-scoring-for-bank-customer-churn-e.streamlit.app/

Key Findings
- Overall churn rate: **20.4%**
- Germany has the highest churn at **32.4%** — double France and Spain
- Age group 46–60 churns at **51.1%** — highest of all segments
- Inactive members churn **88% more** than active members
- Customers with 3+ products churn at **82–100%**

Project Structure
| File | Description |
|------|-------------|
| `app.py` | Main Streamlit dashboard code |
| `European_Bank__1_.csv` | Dataset with 10,000 customer records |
| `requirements.txt` | Python libraries needed |

Dataset Description
| Column | Description |
|--------|-------------|
| `CustomerId` | Unique customer identifier |
| `Geography` | France, Spain, Germany |
| `Gender` | Male / Female |
| `Age` | Customer age |
| `Tenure` | Years with the bank |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products |
| `HasCrCard` | Credit card ownership |
| `IsActiveMember` | Activity indicator |
| `EstimatedSalary` | Estimated annual salary |
| `Exited` | Churn indicator (1 = Churned) |

Dashboard Sections
- **Overview** — Overall churn summary and KPI cards
- **Geography** — Country wise churn comparison
- **Demographics** — Age, gender and tenure patterns
- **Financial Profile** — Balance, credit score and product analysis
- **Risk Scoring** — ML-based churn probability scoring
- **High Value Customers** — Premium customer churn explorer

ML Models Used
- Logistic Regression
- Random Forest Classifier
- XGBoost
- Risk Score Generation (0–100 scale)

Technologies Used
- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn

## 👤 Author
**Name:** Isha Rohit Surve
