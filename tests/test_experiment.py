import pytest
import pandas as pd
import numpy as np
from ab_testing.experiment import ABExperiment

@pytest.fixture
def clean_data():
    return pd.DataFrame({
        'group': ['control']*500 + ['treatment']*500,
        'converted': np.random.choice([0, 1], size=1000)
    })

def test_validate_passes(clean_data):
    exp = ABExperiment(clean_data, group_col='group', outcome_col='converted')
    exp.validate()

def test_validate_fails_missing(clean_data):
    clean_data.loc[0, 'group'] = np.nan
    exp = ABExperiment(clean_data, group_col='group', outcome_col='converted')
    with pytest.raises(ValueError):
        exp.validate()

def test_summary_shape(clean_data):
    exp = ABExperiment(clean_data, group_col='group', outcome_col='converted')
    summary_df = exp.summary()
    assert list(summary_df.columns) == ['group', 'n', 'conversions', 'mean', 'std', 'conversion_rate']
    assert len(summary_df) == 2

def test_run_tests_keys(clean_data):
    exp = ABExperiment(clean_data, group_col='group', outcome_col='converted')
    results = exp.run_tests()
    
    expected_keys = ['conversion_rates', 'absolute_lift', 'relative_lift', 't_test_results', 'chi_square_results']
    for key in expected_keys:
        assert key in results
