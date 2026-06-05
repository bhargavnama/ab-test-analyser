# ab-test-analyzer

A complete, production-ready A/B Testing Framework designed for data scientists and engineers. Built with Python, SciPy, Pandas, SQLite, and Streamlit.

## Project Description

- Built a scalable A/B testing framework integrating statistical modeling and data visualization tools, accelerating experiment analysis.
- Designed an interactive Streamlit UI to present key metrics, significance testing (T-Test, Chi-Square), and power analyses, improving stakeholder decision-making.
- Engineered reusable core libraries with SciPy and Pandas for automated hypothesis testing and sample size estimations.

## Dataset

This project uses the publicly available "E-Commerce A/B Testing" dataset.
It contains ~294,000 rows representing user sessions, including whether a user was in the control or treatment group, which landing page they saw, and whether they converted.

**To get the data:**
Run the included data download script. It will attempt to download the public dataset automatically. If the download fails, it will gracefully fall back to generating a realistic synthetic dataset with the same schema.

```bash
python data/download_data.py
```

## Installation

Ensure you have Python 3.8+ installed, then install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

After installing the dependencies and downloading the data, launch the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

## Module Descriptions

- **`ab_testing/experiment.py`**: Contains the overarching `ABExperiment` class that validates inputs, aggregates results, and runs statistical tests and power analyses.
- **`ab_testing/stats.py`**: The `StatisticalTests` class provides methods for rigorous statistical evaluations, including two-sample t-tests and Chi-Square tests.
- **`ab_testing/power_analysis.py`**: The `PowerAnalysis` class provides methods for computing required sample sizes and analyzing test sensitivity.
- **`ab_testing/utils.py`**: Helpful utility functions for data loading, SQLite database operations, formatting, and mathematical computations (like Cohen's d).
- **`sql/session_aggregation.sql`**: Contains SQLite-compatible queries for aggregating session and conversion data directly in SQL.
- **`data/download_data.py`**: Script for fetching the Kaggle e-commerce A/B testing dataset or generating synthetic mock data.

## Example Usage

```python
import pandas as pd
from ab_testing.experiment import ABExperiment

# Load your data
df = pd.read_csv("data/ab_data.csv")

# Initialize the experiment framework
experiment = ABExperiment(df, group_col='group', outcome_col='converted', 
                          control_label='control', treatment_label='treatment')

# Validate data
experiment.validate()

# Get summary
print(experiment.summary())

# Run statistical tests
results = experiment.run_tests()
print(results)
```

## Screenshots

*(Add screenshots of the Streamlit app here)*

## License

MIT
