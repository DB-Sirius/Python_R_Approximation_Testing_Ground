import pytest
import pandas as pd
import numpy as np
import sys
import os
from utility_functions import generate_equal_metadata, generate_inferior_metadata

# Add the root of the project to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from treshold_method import (
    generate_metadata,
    approximate_R_for_query,
)

# --- 2D Base Test Cases ---

test_cases = [
    (
        "independent_case",
        pd.DataFrame({
            'A': [1]*5 + [2]*5,
            'B': [1,2,1,2,1]*2,
            'Count': [1]*10
        }),
        {'A': (1, 1), 'B': (1, 1)},
        0.3
    ),
    (
        "dependent_case",
        pd.DataFrame({
            'A': [1,2,1,2],
            'B': [1,2,1,2],
            'Count': [1]*4
        }),
        {'A': (1, 1), 'B': (1, 1)},
        0.5
    ),
    (
        "zero_match_case",
        pd.DataFrame({
            'A': [1,1,2,2],
            'B': [1,2,1,2],
            'Count': [1]*4
        }),
        {'A': (3, 3), 'B': (4, 4)},
        0.0
    ),
    (
        "full_match_case",
        pd.DataFrame({
            'A': [1]*10,
            'B': [1]*10,
            'Count': [1]*10
        }),
        {'A': (1, 1), 'B': (1, 1)},
        1.0
    ),
    (
        "full_overlap",
        pd.DataFrame({
            'A': [1,2,3,4,5,6,7,8,9,10],
            'B': [1,2,3,4,5,6,7,8,9,10],
            'Count': [1]*10
        }),
        {'A': (1, 5), 'B': (1, 5)},
        0.5
    ),
    (
        "full_no_overlap",
        pd.DataFrame({
            'A': [1,2,3,4,5,6,7,8,9,10],
            'B': [1,2,3,4,5,6,7,8,9,10],
            'Count': [1]*10
        }),
                {'A': (1, 5), 'B': (6, 10)},
        0.0
    )
]

@pytest.mark.parametrize("case_name,df,query,expected", test_cases, ids=[c[0] for c in test_cases])
def test_exact_expected_results(case_name, df, query, expected):
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == expected


# --- Additional Edge Cases ---

def test_mixed_dependency_and_independence():
    df = pd.DataFrame({
        'A': [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        'B': [1, 1, 5 , 6, 7 , 8, 5, 5, 5, 6],
        'Count': [1]*10
    })
    query = {'A': (1, 2), 'B': (1, 5)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 0.28

def test_single_dimension_query():
    df = pd.DataFrame({
        'A': [1]*4 + [2]*6,
        'B': [1]*10,
        'Count': [1]*10
    })
    query = {'A': (2, 2)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 6 / 10

def test_interval_with_l_eq_u():
    df = pd.DataFrame({
        'A': [1,1,2,2],
        'B': [1,2,1,2],
        'Count': [1]*4
    })
    query = {'A': (2, 2), 'B': (2, 2)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 0.25

def test_non_overlapping_range_yields_zero():
    df = pd.DataFrame({
        'A': [1,2,3],
        'B': [4,5,6],
        'Count': [1]*3
    })
    query = {'A': (10, 20), 'B': (30, 40)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert result == 0.0

def test_negative_value_query():
    df = pd.DataFrame({
        'A': [-1, -2, -1, -2],
        'B': [1, 1, 2, 2],
        'Count': [1]*4
    })
    query = {'A': (-1, -1), 'B': (1, 1)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 0.25


# --- 3D Tests ---

def test_3d_fully_independent():
    df = pd.DataFrame({
        'A': [1]*4 + [2]*4,
        'B': [1,2]*4,
        'C': [1,1,2,2]*2,
        'Count': [1]*8
    })
    query = {'A': (1,1), 'B': (1,1), 'C': (1,1)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    expected = (4/8)*(4/8)*(4/8)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == expected

def test_3d_full_match():
    df = pd.DataFrame({
        'A': [1]*10,
        'B': [1]*10,
        'C': [1]*10,
        'Count': [1]*10
    })
    query = {'A': (1,1), 'B': (1,1), 'C': (1,1)}
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 1.0

def test_3d_mixed_metadata():
    df = pd.DataFrame({
        'A': [1,1,1,1,1,2,2,2,2,2],
        'B': [1,2,1,2,1,2,1,2,1,5],
        'C': [5,5,5,5,5,6,6,6,6,6],
        'Count': [1]*10
    })
    query = {'A': (1,2), 'B': (1,2), 'C': (5,5)}
    
    meta_equal = generate_equal_metadata(df)
    metadata_inferior = generate_inferior_metadata(df)
    metadata = generate_metadata(df)
    result = approximate_R_for_query(df, meta_equal, metadata_inferior, query, metadata)
    assert pytest.approx(result, 0.0001) == 0.45