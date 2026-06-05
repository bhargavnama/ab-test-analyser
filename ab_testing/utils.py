import sqlite3
import pandas as pd
import numpy as np

def load_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame and perform basic cleaning.
    """
    df = pd.read_csv(path)
    return df

def load_sqlite(db_path: str, query: str) -> pd.DataFrame:
    """
    Run an SQL query against a SQLite database and return a DataFrame.
    """
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    return df

def cohen_d(group_a: pd.Series, group_b: pd.Series) -> float:
    """
    Manually calculate Cohen's d for two independent groups.
    """
    n1, n2 = len(group_a), len(group_b)
    var1, var2 = np.var(group_a, ddof=1), np.var(group_b, ddof=1)
    
    if n1 + n2 - 2 == 0:
        return 0.0
        
    # Calculate pooled standard deviation
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    pooled_std = np.sqrt(pooled_var)
    
    if pooled_std == 0:
        return 0.0
        
    return (np.mean(group_b) - np.mean(group_a)) / pooled_std

def format_pvalue(p: float) -> str:
    """
    Format a p-value as "p < 0.001" or "p = 0.043".
    """
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"

def make_contingency_table(df: pd.DataFrame, group_col: str, outcome_col: str) -> pd.DataFrame:
    """
    Create a 2x2 contingency table (group x outcome).
    """
    return pd.crosstab(df[group_col], df[outcome_col])

def load_and_aggregate_sqlite(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Creates an in-memory SQLite DB from the DataFrame, runs the aggregation SQL,
    and returns results as a DataFrame.
    """
    with sqlite3.connect(':memory:') as conn:
        df.to_sql('experiment_data', conn, index=False, if_exists='replace')
        result_df = pd.read_sql_query(query, conn)
    return result_df
