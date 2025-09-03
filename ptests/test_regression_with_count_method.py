import pytest
import pandas as pd
import sys
import os
from utility_functions import generate_equal_count_metadata, generate_inferior_count_metadata

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from regression_with_count_method import (
    generate_metadata,
    approximate_R_for_query
)

# --- Regression Model-Based Test Cases ---

test_cases = [
    ("independent_case",
    pd.DataFrame({
        'A': [1,1,1,1,1,2,2,2,2,2],
        'B': [1,2,1,2,1,2,1,2,1,2],
        'Count': [1]*10
    }),
    {'A': (1, 1), 'B': (1, 1)},
    pytest.approx(0.25, 0.001)
    ),
    (
        "perfect_regression",
        pd.DataFrame({
            'A': [10, 20, 30, 40],
            'D': [30, 50, 70, 90],  # D = 2*A + 10
            'Count': [1]*4
        }),
        {'A': (20, 30), 'D': (50, 70)},
        pytest.approx(0.5,0.01)
    ),
    (
        "regression_no_overlap",
        pd.DataFrame({
            'A': [10, 20, 30, 40],
            'D': [30, 50, 70, 90],
            'Count': [1]*4
        }),
        {'A': (10, 10), 'D': (80, 100)},
        0.0
    ),
    (
        "uncorrelated_fallback",
        pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'D': [10, 30, 20, 25, 15],
            'Count': [1]*5
        }),
        {'A': (2, 4), 'D': (15, 25)},
        pytest.approx((3/5)*(3/5), 0.05) # marginal approximation
    ),
    (
        "zero_std_dev",
        pd.DataFrame({
            'A': [1, 2, 3, 4],
            'D': [100, 100, 100, 100],
            'Count': [1]*4
        }),
        {'A': (2, 3), 'D': (95, 105)},
        0.5  # falls inside range
    ),
    (
        "zero_sum_squared_diff",
        pd.DataFrame({
            'A': [5]*4,
            'D': [20, 21, 19, 23],
            'Count': [1]*4
        }),
        {'A': (5, 5), 'D': (19, 21)},
        pytest.approx(0.75, 0.01)
    ),
    (
        "single_value_range",
        pd.DataFrame({
            'A': [10, 20, 30, 40],
            'D': [30, 50, 70, 90],
            'Count': [1]*4
        }),
        {'A': (20, 20), 'D': (50, 50)},
        pytest.approx(0.25, 0.01)
    ),
    (
        "multi_model_usage",
        pd.DataFrame({
            'A': [10, 20, 30, 40],
            'B': [5, 10, 15, 20],
            'D': [30, 50, 70, 90],
            'Count': [1]*4
        }),
        {'A': (10, 30), 'B': (5, 15), 'D': (30, 70)},
        pytest.approx(0.5, 0.2)
    ),
    (
        "partial_metadata",
        pd.DataFrame({
            'A': [1, 2, 3, 4],
            'B': [2, 4, 6, 8],  # correlated
            'C': [1, 4, 2, 1],  # random
            'Count': [1]*4
        }),
        {'A': (2, 3), 'B': (4, 6), 'C': (2, 4)},
        pytest.approx((0.5)*(0.5), 0.1)  # B|A handled by model, C fallback
    ),
    (
        "negative_values",
        pd.DataFrame({
            'A': [-10, -5, 0, 5],
            'D': [-20, -11, 0, 10],
            'Count': [1]*4
        }),
        {'A': (-10, 0), 'D': (-25, 4)},
        pytest.approx(0.75, 0.1)
    ),
    (
        "close_values_need_to_be_fixed",
        pd.DataFrame({
            'A': [-10, -5, 0, 5],
            'D': [-20, -11, 0, 10],
            'Count': [1]*4
        }),
        {'A': (-10, 0), 'D': (-20, 0)},
        pytest.approx(0.75, 0.1)
    ),
    (
        "Count variation",
        pd.DataFrame({
            'A': [1,2,3,4,5],
            'D': [5, 11, 14, 20, 27],
            'Count': [100, 1, 1, 1, 1]
        }),
        {'A': (1, 2), 'D': (5, 12)},
        pytest.approx(0.98, 0.05)
    ),
    
]
@pytest.mark.parametrize("case_name,df,query,expected", test_cases, ids=[c[0] for c in test_cases])
def test_regression_method(case_name, df, query, expected):
    meta_equal = generate_equal_count_metadata(df)
    meta_inferior = generate_inferior_count_metadata(df)
    metadata = generate_metadata(df)
    total_count = df["Count"].sum()

    result = approximate_R_for_query(df, meta_equal, meta_inferior, query, metadata, wholeDataSize=total_count)
    assert result == expected