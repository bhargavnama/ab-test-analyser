import pandas as pd
from .stats import StatisticalTests
from .power_analysis import PowerAnalysis

class ABExperiment:
    """
    Core class to represent and analyze an A/B Testing experiment.
    """
    
    def __init__(self, df: pd.DataFrame, group_col: str, outcome_col: str, 
                 control_label: str = "control", treatment_label: str = "treatment"):
        self.df = df.copy()
        self.group_col = group_col
        self.outcome_col = outcome_col
        self.control_label = control_label
        self.treatment_label = treatment_label
        self.results = {}
        
    def validate(self) -> None:
        """
        Check for missing values, unexpected group labels, duplicate user IDs.
        Raises ValueError if validation fails.
        """
        # Check for missing values
        if self.df[self.group_col].isnull().any() or self.df[self.outcome_col].isnull().any():
            raise ValueError("Data contains missing values in group or outcome columns.")
            
        # Check group labels
        unique_groups = self.df[self.group_col].unique()
        if set(unique_groups) != {self.control_label, self.treatment_label}:
            raise ValueError(f"Unexpected group labels found: {unique_groups}. Expected: {self.control_label, self.treatment_label}")
            
        # Check if outcome is binary (0 or 1)
        if not set(self.df[self.outcome_col].unique()).issubset({0, 1}):
            raise ValueError("Outcome column must be binary (0 and 1).")
            
        # Check for duplicate user_ids (if user_id column exists)
        if 'user_id' in self.df.columns:
            if self.df['user_id'].duplicated().any():
                raise ValueError("Duplicate user IDs found in the dataset.")
                
    def summary(self) -> pd.DataFrame:
        """
        Returns per-group counts, conversions, conversion rates, mean, std.
        """
        grouped = self.df.groupby(self.group_col)[self.outcome_col]
        summary_df = grouped.agg(
            n='count',
            conversions='sum',
            mean='mean',
            std='std'
        ).reset_index()
        summary_df['conversion_rate'] = summary_df['mean']
        return summary_df
        
    def run_tests(self) -> dict:
        """
        Calls stats.py methods to run statistical tests, returns full results.
        """
        self.results = StatisticalTests.conversion_rate_comparison(self.df, self.group_col, self.outcome_col)
        return self.results
        
    def run_power_analysis(self, desired_power: float = 0.80) -> dict:
        """
        Runs power analysis based on observed effect size.
        """
        if not self.results:
            self.run_tests()
            
        effect_size = self.results['t_test_results']['effect_size']
        if effect_size == 0:
            effect_size = 1e-5 # prevent completely zero effect size error
            
        return PowerAnalysis.compute_sample_size(effect_size=abs(effect_size), power=desired_power)
        
    def generate_report(self) -> str:
        """
        Return a human-readable Markdown text summary of all results.
        """
        if not self.results:
            self.run_tests()
            
        t_res = self.results['t_test_results']
        chi_res = self.results['chi_square_results']
        rates = self.results['conversion_rates']
        
        report = f"""# A/B Test Results Report

## Summary
- **Control Group (`{self.control_label}`):** {rates.get(self.control_label, 0):.2%} conversion rate
- **Treatment Group (`{self.treatment_label}`):** {rates.get(self.treatment_label, 0):.2%} conversion rate
- **Absolute Lift:** {self.results['absolute_lift']:.4f}
- **Relative Lift:** {self.results['relative_lift']:.2%}

## Two-Sample T-Test (Welch's)
- **T-Statistic:** {t_res['t_stat']:.4f}
- **P-Value:** {t_res['p_value']:.4e}
- **95% Confidence Interval:** [{t_res['ci_lower']:.4f}, {t_res['ci_upper']:.4f}]
- **Effect Size (Cohen's d):** {t_res['effect_size']:.4f}
- **Significant (alpha=0.05):** {'Yes' if t_res['significant'] else 'No'}

## Chi-Square Test
- **Chi-Square Statistic:** {chi_res['chi2_stat']:.4f}
- **P-Value:** {chi_res['p_value']:.4e}
- **Degrees of Freedom:** {chi_res['dof']}
- **Significant (alpha=0.05):** {'Yes' if chi_res['significant'] else 'No'}

## Conclusion
"""
        if t_res['significant'] or chi_res['significant']:
            report += "The test results are statistically significant. There is a detectable difference between the groups."
        else:
            report += "The test results are NOT statistically significant. We cannot conclude that there is a difference between the groups."
            
        return report
