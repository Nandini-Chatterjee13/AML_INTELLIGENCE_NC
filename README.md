
# AML Intelligence

### An Interactive Anti-Money Laundering Analytics Dashboard

AML Intelligence is a Python-based portfolio project that demonstrates analytical techniques used in anti-money laundering (AML) monitoring and financial crime risk analysis.

The project combines transaction analysis, anomaly detection, customer risk scoring, and investigation case management in an interactive Streamlit dashboard.

## Project Objectives

- Analyse transaction activity and customer behaviour.
- Identify unusual transaction patterns and potential anomalies.
- Generate transaction monitoring alerts.
- Assess customer risk using analytical indicators.
- Support investigation tracking and audit-log review.
- Present analytical outputs through an interactive dashboard.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- NetworkX

## Project Structure

```text
AML_Intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── src/
├── tests/
└── visualisations/
```

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/AML_Intelligence.git
   ```

2. Move into the project directory:

   ```bash
   cd AML_Intelligence
   ```

3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Launch the dashboard:

   ```bash
   streamlit run app.py
   ```

## Dashboard

The Streamlit dashboard provides an overview of:

- Transaction volumes
- AML monitoring alerts
- High-risk customers
- Open investigation cases
- Customer risk distribution
- Availability of the project's analytical datasets

## Analytical Modules

The source code includes modules for transaction preprocessing, exploratory analysis, anomaly detection, transaction monitoring, risk scoring, customer behavioural analysis, geographical risk analysis, transaction network analysis, and investigation case management.

## Important Disclaimer

This is an educational portfolio project using synthetic transaction data and illustrative AML monitoring rules. Its alerts and risk indicators are not proof of money laundering or other financial crime. The project is not a production-ready banking compliance system and should not be used to make real customer decisions.

## Author

Developed as a Python and financial crime analytics portfolio project.
