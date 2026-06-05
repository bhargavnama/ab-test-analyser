import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.stats.power as smp
import matplotlib.pyplot as plt

class PowerAnalysis:
    """
    A class for statistical power analysis and sample size computations.
    """
    
    @staticmethod
    def compute_sample_size(effect_size: float, alpha: float = 0.05, power: float = 0.80, ratio: float = 1.0) -> dict:
        """
        Computes the required sample size for an independent two-sample t-test.
        
        Args:
            effect_size (float): Cohen's d effect size
            alpha (float): Significance level (Type I error rate)
            power (float): Statistical power (1 - Type II error rate)
            ratio (float): Ratio of sample sizes (n2/n1). Default 1.0 (equal sizes).
            
        Returns:
            dict: {effect_size, alpha, power, sample_size_per_group, total_sample_size}
        """
        analysis = smp.TTestIndPower()
        n_per_group = analysis.solve_power(effect_size=effect_size, power=power, alpha=alpha, ratio=ratio, alternative='two-sided')
        
        n_per_group = np.ceil(n_per_group)
        
        return {
            'effect_size': float(effect_size),
            'alpha': float(alpha),
            'power': float(power),
            'sample_size_per_group': int(n_per_group),
            'total_sample_size': int(n_per_group * (1 + ratio))
        }
        
    @staticmethod
    def compute_effect_size_from_rates(p1: float, p2: float) -> float:
        """
        Computes Cohen's h effect size for two proportions.
        formula: 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
        We take the absolute value as typical for sample size calculations.
        
        Args:
            p1 (float): Proportion 1
            p2 (float): Proportion 2
            
        Returns:
            float: Cohen's h
        """
        h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
        return abs(float(h))
        
    @staticmethod
    def plot_power_curve(effect_sizes: list, alpha: float = 0.05, power: float = 0.80) -> plt.Figure:
        """
        Plots sample size vs effect size curve.
        
        Args:
            effect_sizes (list): List of effect sizes to plot
            alpha (float): Significance level
            power (float): Target power
            
        Returns:
            matplotlib.figure.Figure: The figure object
        """
        analysis = smp.TTestIndPower()
        fig, ax = plt.subplots(figsize=(8, 5))
        
        sample_sizes = [
            analysis.solve_power(effect_size=es, power=power, alpha=alpha, ratio=1.0, alternative='two-sided') 
            for es in effect_sizes
        ]
        
        ax.plot(effect_sizes, sample_sizes, marker='o', linestyle='-', color='b')
        ax.set_title(f'Sample Size vs Effect Size (Power={power}, Alpha={alpha})')
        ax.set_xlabel("Effect Size (Cohen's d / h)")
        ax.set_ylabel('Required Sample Size per Group')
        ax.grid(True, linestyle='--', alpha=0.7)
        
        return fig
        
    @staticmethod
    def sensitivity_analysis(base_rate: float, min_lift: float, max_lift: float, steps: int = 20) -> pd.DataFrame:
        """
        Returns a DataFrame mapping lifts to required sample sizes.
        
        Args:
            base_rate (float): Base conversion rate (0 to 1)
            min_lift (float): Minimum relative lift (e.g. 0.01 for 1%)
            max_lift (float): Maximum relative lift (e.g. 0.10 for 10%)
            steps (int): Number of steps in the analysis
            
        Returns:
            pd.DataFrame: DataFrame with columns [relative_lift, absolute_rate, effect_size, sample_size_per_group]
        """
        lifts = np.linspace(min_lift, max_lift, steps)
        results = []
        
        for lift in lifts:
            treatment_rate = base_rate * (1 + lift)
            # Cap treatment rate at 1.0
            treatment_rate = min(treatment_rate, 1.0)
            
            es = PowerAnalysis.compute_effect_size_from_rates(base_rate, treatment_rate)
            # Avoid division by zero if effect size is 0
            if es > 0:
                ss = PowerAnalysis.compute_sample_size(effect_size=es)['sample_size_per_group']
            else:
                ss = np.nan
                
            results.append({
                'relative_lift': lift,
                'absolute_rate': treatment_rate,
                'effect_size': es,
                'sample_size_per_group': ss
            })
            
        return pd.DataFrame(results)
