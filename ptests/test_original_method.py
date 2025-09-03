import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add the root of the project to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from original_method import (
    approximate_R_for_query,
    generate_equal_metadata,
    generate_inferior_metadata
)

def run_single_test(data, query, tol=1e-6):
    metadata_equal = generate_equal_metadata([data])
    metadata_inferior = generate_inferior_metadata([data])

    approx_result = approximate_R_for_query(
        data,
        metadata_equal,
        metadata_inferior,
        query,
        wholeDataSize=len(data)
    )

    # Expected result is the product of marginal proportions
    expected_result = np.prod([
        len(data[(data[dim] >= low) & (data[dim] <= high)]) / len(data)
        for dim, (low, high) in query.items()
    ])

    return np.isclose(approx_result, expected_result, atol=tol), approx_result, expected_result

# Test cases
@pytest.mark.parametrize("data,query", [
    # 1. Full match
    (pd.DataFrame({'A': [1,2,3], 'B': [1,2,3], 'Count': [10,10,10]}),
     {'A': (1,3), 'B': (1,3)}),

    # 2. No match
    (pd.DataFrame({'A': [1,2,3], 'B': [1,2,3], 'Count': [10,10,10]}),
     {'A': (10,20), 'B': (10,20)}),

    # 3. One dimension
    (pd.DataFrame({'A': [1,2,3,4], 'B': [0,0,0,0], 'Count': [1,2,3,4]}),
     {'A': (2,3)}),

    # 4. Overlapping middle
    (pd.DataFrame({'A': [1,2,3,4], 'B': [10,20,30,40], 'Count': [1,1,1,1]}),
     {'A': (2,3), 'B': (10,30)}),

    # 5. Repeated values
    (pd.DataFrame({'A': [1,1,2,2], 'B': [3,3,4,4], 'Count': [1,1,1,1]}),
     {'A': (1,2), 'B': (3,4)}),

    # 6. Large random dataset
    (pd.DataFrame({
        'A': np.random.randint(0, 100, 1000),
        'B': np.random.randint(0, 100, 1000),
        'Count': np.random.randint(1, 5, 1000)
    }),
     {'A': (10, 50), 'B': (20, 70)}),

    # 7. Negative values
    (pd.DataFrame({'A': [-5, -3, 0, 2], 'B': [-1, -2, -3, -4], 'Count': [1,2,3,4]}),
     {'A': (-5, 0), 'B': (-3, -1)}),

     # 8. Single value query
    (pd.DataFrame({'A': [1,2,3], 'B': [2,2,2], 'Count': [1,1,1]}),
     {'A': (1,1), 'B': (2,2)}),

     # 9. Inverted range
    (pd.DataFrame({'A': [1,2,3], 'B': [4,5,6], 'Count': [1,1,1]}),
     {'A': (3,1), 'B': (6,4)}),
], ids=[
    "full_match",
    "no_match",
    "one_dim",
    "overlap_middle",
    "repeated_values",
    "large_random",
    "negatives",
    "single_value",
    "inverted_range"
])


def test_row_based_r_method(data, query):
    passed, approx, expected = run_single_test(data, query)
    assert passed, f"FAILED for query {query}. Approx: {approx}, Expected: {expected}"