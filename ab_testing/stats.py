import pandas as pd
import numpy as np
import scipy.stats as stats
from .utils import cohen_d, make_contingency_table

class StatisticalTests:
    """
    A class containing various statistical tests for A/B testing.
    """
    
    @staticmethod
    def two_sample_ttest(group_a: pd.Series, group_b: pd.Series) -> dict:
        """
        Runs a two-sample Welch's t-test (equal_var=False).
        
        Args:
            group_a (pd.Series): First group data (e.g., control)
            group_b (pd.Series): Second group data (e.g., treatment)
            
        Returns:
            dict: {t_stat, p_value, ci_lower, ci_upper, effect_size, significant}
        """
        # Run scipy ttest
        t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)
        
        # Calculate 95% CI
        mean_a, mean_b = np.mean(group_a), np.mean(group_b)
        std_a, std_b = np.std(group_a, ddof=1), np.std(group_b, ddof=1)
        n_a, n_b = len(group_a), len(group_b)
        
        # Standard Error of the Mean (SEM)
        se = np.sqrt(std_a**2 / n_a + std_b**2 / n_b)
        
        # Degrees of freedom for Welch's t-test
        dof = (std_a**2 / n_a + std_b**2 / n_b)**2 / \
              ((std_a**2 / n_a)**2 / (n_a - 1) + (std_b**2 / n_b)**2 / (n_b - 1))
              
        # t critical value for 95% CI
        t_crit = stats.t.ppf(0.975, dof)
        
        diff = mean_b - mean_a
        margin_of_error = t_crit * se
        ci_lower = diff - margin_of_error
        ci_upper = diff + margin_of_error
        
        # Effect size (Cohen's d)
        effect_size = cohen_d(group_a, group_b)
        
        return {
            't_stat': float(t_stat),
            'p_value': float(p_value),
            'ci_lower': float(ci_lower),
            'ci_upper': float(ci_upper),
            'effect_size': float(effect_size),
            'significant': bool(p_value < 0.05)
        }

    @staticmethod
    def chi_square_test(contingency_table: pd.DataFrame) -> dict:
        """
        Runs a Chi-Square test of independence.
        
        Args:
            contingency_table (pd.DataFrame): A 2x2 contingency table
            
        Returns:
            dict: {chi2_stat, p_value, dof, expected_frequencies, significant}
        """
        chi2_stat, p_value, dof, expected_frequencies = stats.chi2_contingency(contingency_table)
        
        return {
            'chi2_stat': float(chi2_stat),
            'p_value': float(p_value),
            'dof': int(dof),
            'expected_frequencies': expected_frequencies.tolist(),
            'significant': bool(p_value < 0.05)
        }
        
    @staticmethod
    def conversion_rate_comparison(df: pd.DataFrame, group_col: str, outcome_col: str) -> dict:
        """
        Compares conversion rates between two groups using both t-test and chi-square.
        
        Args:
            df (pd.DataFrame): The dataset
            group_col (str): Column name for the group (control/treatment)
            outcome_col (str): Column name for the binary outcome (0/1)
            
        Returns:
            dict: Combined results including conversion rates, lifts, and test results.
        """
        groups = df[group_col].unique()
        if len(groups) != 2:
            raise ValueError(f"Expected exactly 2 groups, but found {len(groups)}: {groups}")
            
        groups = sorted(groups)
        group_a_name, group_b_name = groups[0], groups[1]
        
        group_a_data = df[df[group_col] == group_a_name][outcome_col]
        group_b_data = df[df[group_col] == group_b_name][outcome_col]
        
        rate_a = group_a_data.mean()
        rate_b = group_b_data.mean()
        
        abs_lift = rate_b - rate_a
        rel_lift = (rate_b - rate_a) / rate_a if rate_a > 0 else 0.0
        
        # T-test
        t_results = StatisticalTests.two_sample_ttest(group_a_data, group_b_data)
        
        # Chi-Square
        contingency_table = make_contingency_table(df, group_col, outcome_col)
        chi2_results = StatisticalTests.chi_square_test(contingency_table)
        
        return {
            'conversion_rates': {
                group_a_name: float(rate_a),
                group_b_name: float(rate_b)
            },
            'absolute_lift': float(abs_lift),
            'relative_lift': float(rel_lift),
            't_test_results': t_results,
            'chi_square_results': chi2_results
        }
