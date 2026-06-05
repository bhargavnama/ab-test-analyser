import pytest
import numpy as np
from ab_testing.power_analysis import PowerAnalysis

def test_sample_size_known():
    result = PowerAnalysis.compute_sample_size(effect_size=0.2, alpha=0.05, power=0.8)
    
    assert 350 < result['sample_size_per_group'] < 430
    assert result['effect_size'] == 0.2
    assert result['power'] == 0.8
    assert result['alpha'] == 0.05

def test_effect_size_from_rates():
    es = PowerAnalysis.compute_effect_size_from_rates(0.1, 0.12)
    assert np.isclose(es, 0.0639, atol=1e-3)
