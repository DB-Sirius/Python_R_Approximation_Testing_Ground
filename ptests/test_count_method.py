import pytest
import pandas as pd
import numpy as np
import sys
import os
from utility_functions import generate_equal_count_metadata, generate_inferior_count_metadata

# Ensure the root of the project is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from count_method import (
    approximate_R_for_query,
)

# Helper to run one test case
def run_single_test(data, query, tol=1e-6):
    metadata_equal = generate_equal_count_metadata(data)
    metadata_inferior = generate_inferior_count_metadata(data)
    total_count = data['Count'].sum()

    approx_result = approximate_R_for_query(
        data,
        metadata_equal,
        metadata_inferior,
        query,
        wholeDataSize=total_count
    )

    # Exact result using filtering
    R_values = []
    for dim, (low, high) in query.items():
        filtered = data[(data[dim] >= low) & (data[dim] <= high)]
        R_values.append(filtered['Count'].sum())
    expected_result = np.prod(R_values)

    return np.isclose(approx_result, expected_result, atol=tol), approx_result, expected_result

# Test cases
@pytest.mark.parametrize("data,query", [
    # 1. All match
    (pd.DataFrame({'A': [1,2,3], 'B': [4,5,6], 'C': [7,8,9], 'Count': [1,1,1]}),
     {'A': (1,3), 'B': (4,6), 'C': (7,9)}),

    # 2. None match
    (pd.DataFrame({'A': [1,2,3], 'B': [4,5,6], 'C': [7,8,9], 'Count': [1,1,1]}),
     {'A': (10,20), 'B': (10,20), 'C': (10,20)}),

    # 3. Single value ranges
    (pd.DataFrame({'A': [1,1,1], 'B': [2,2,2], 'C': [3,3,3], 'Count': [1,1,1]}),
     {'A': (1,1), 'B': (2,2), 'C': (3,3)}),

    # 4. One dimension only
    (pd.DataFrame({'A': [1,2,3,4], 'B': [0,0,0,0], 'C': [0,0,0,0], 'Count': [1,2,3,4]}),
     {'A': (2,3)}),

    # 5. Full range
    (pd.DataFrame({'A': [1,2,3], 'B': [1,2,3], 'C': [1,2,3], 'Count': [1,2,3]}),
     {'A': (1,3), 'B': (1,3), 'C': (1,3)}),

    # 6. Repeated values
    (pd.DataFrame({'A': [1,1,2,2], 'B': [3,3,4,4], 'C': [5,5,6,6], 'Count': [1,1,1,1]}),
     {'A': (1,2), 'B': (3,4), 'C': (5,6)}),

    # 7. Non-overlapping ranges
    (pd.DataFrame({'A': [1,2,3,4], 'B': [5,6,7,8], 'C': [9,10,11,12], 'Count': [1,1,1,1]}),
     {'A': (10,20), 'B': (10,20), 'C': (10,20)}),

    # 8. Overlapping random ranges
    (pd.DataFrame({'A': [1,2,3,4], 'B': [10,20,30,40], 'C': [100,200,300,400], 'Count': [5,10,15,20]}),
     {'A': (2,3), 'B': (10,30), 'C': (100,300)}),

    # 9. Large dataset
    (pd.DataFrame({
        'A': np.random.randint(0, 100, 1000),
        'B': np.random.randint(0, 100, 1000),
        'C': np.random.randint(0, 100, 1000),
        'Count': np.random.randint(1, 5, 1000)
    }),
     {'A': (10, 50), 'B': (20, 70), 'C': (30, 90)}),

    # 10. Negative values
    (pd.DataFrame({'A': [-5, -3, 0, 2], 'B': [-1, -2, -3, -4], 'C': [-10, -20, -30, -40], 'Count': [1,2,3,4]}),
     {'A': (-5, 0), 'B': (-3, -1), 'C': (-30, -10)}),

     # 11. Inverted range
    (pd.DataFrame({'A': [1,2,3], 'B': [4,5,6], 'C': [7,8,9], 'Count': [1,1,1]}),
     {'A': (3,1), 'B': (6,4), 'C': (9,7)}),
], ids=[
    "all_match",
    "none_match",
    "single_value_ranges",
    "one_dimension_only",
    "full_range",
    "repeated_values",
    "non_overlapping_ranges",
    "overlapping_random_ranges",
    "large_dataset",
    "negative_values",
    "inverted_range_undefined"
])

def test_approximate_vs_exact(data, query):
    passed, approx, expected = run_single_test(data, query)
    assert passed, f"FAILED for query {query}. Approx: {approx}, Expected: {expected}"