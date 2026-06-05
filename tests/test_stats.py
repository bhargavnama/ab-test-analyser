import pytest
import pandas as pd
import numpy as np
from ab_testing.stats import StatisticalTests
from ab_testing.utils import cohen_d, make_contingency_table

def test_ttest_significant():
    np.random.seed(42)
    group_a = pd.Series(np.random.normal(loc=10, scale=2, size=100))
    group_b = pd.Series(np.random.normal(loc=12, scale=2, size=100))
    
    result = StatisticalTests.two_sample_ttest(group_a, group_b)
    
    assert result['p_value'] < 0.05
    assert result['significant'] is True

def test_ttest_not_significant():
    np.random.seed(42)
    group_a = pd.Series(np.random.normal(loc=10, scale=2, size=100))
    group_b = pd.Series(np.random.normal(loc=10, scale=2, size=100))
    
    result = StatisticalTests.two_sample_ttest(group_a, group_b)
    
    assert result['p_value'] > 0.05
    assert result['significant'] is False

def test_chi_square():
    data = pd.DataFrame({
        'group': ['control']*1000 + ['treatment']*1000,
        'converted': [1]*100 + [0]*900 + [1]*150 + [0]*850
    })
    
    contingency_table = make_contingency_table(data, 'group', 'converted')
    result = StatisticalTests.chi_square_test(contingency_table)
    
    assert result['chi2_stat'] > 10.0
    assert result['p_value'] < 0.05
    assert result['significant'] is True

def test_effect_size():
    group_a = pd.Series([1, 2, 3, 4, 5])
    group_b = pd.Series([2, 3, 4, 5, 6])
    
    d = cohen_d(group_a, group_b)
    
    assert np.isclose(d, 0.6324555)
