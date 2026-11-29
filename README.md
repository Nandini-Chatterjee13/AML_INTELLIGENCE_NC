# AML Intelligence – Financial Crime Analytics Platform
🚀 [Launch AML Intelligence Dashboard](https://amlintelligencenc-fgexs4hnsnlssdmcxn5bdx.streamlit.app/) 
An end-to-end Python-based Anti-Money Laundering (AML) analytics platform designed to demonstrate financial crime detection, transaction monitoring, customer risk assessment, and investigation workflows.

## Key Features

- **Transaction Monitoring:** Identify potentially suspicious transaction activity.
- **Anomaly Detection:** Detect unusual transaction patterns and deviations.
- **Customer Risk Scoring:** Assess customer-level risk using analytical indicators.
- **Behavioural Analysis:** Examine customer transaction behaviour.
- **Suspicious Activity Detection:** Identify patterns associated with potential financial crime.
- **Transaction Network Analysis:** Explore relationships and connections between transactions and entities.
- **Case Management:** Track investigation cases, statuses, and review notes.
- **Audit Logging:** Maintain an investigation activity trail.
- **Interactive Dashboard:** Explore analytical outputs through a Streamlit interface.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn (where implemented)
- Plotly
- Streamlit
- Pytest

## Project Structure

```text
AML_Intelligence/
├── app.py
├── requirements.txt
├── README.md
├── src/
├── tests/
├── visualisations/
├── data/
│   ├── raw/
│   └── processed/
└── reports/
```

*The structure above is illustrative; adjust it to match the actual repository.*

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/Nandini-Chatterjee13/AML_INTELLIGENCE_NC.git
cd AML_INTELLIGENCE_NC
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate it on Windows:

```bash
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Testing

Run the project test suite using:

```bash
python -m pytest -v
```

## Project Objective

This project demonstrates how Python-based data analytics can support AML monitoring, suspicious activity identification, financial crime risk assessment, and structured investigation workflows.

## Disclaimer

This is an educational portfolio project. Its outputs are not a substitute for regulated AML systems, professional investigations, or financial institution compliance procedures.

## Author

**Nandini Chatterjee**

GitHub: [Nandini-Chatterjee13](https://github.com/Nandini-Chatterjee13)
