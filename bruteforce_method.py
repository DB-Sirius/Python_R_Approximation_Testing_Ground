import pandas as pd
import numpy as np
from sortedcontainers import SortedDict
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from utility_functions import get_value_within_bounds_from_metadata

def has_metadata():
    return False


def approximate_R_for_query(data, metadata_equal, metadata_inferior, query=None, metadata=None, wholeDataSize=0):
    if query is None:
        raise ValueError("Query must be provided with thresholds for each dimension.")
    total_sum_count = 0
    for row in data.itertuples():
        for column in query.keys():
            if column not in data.columns:
                raise ValueError(f"Column '{column}' not found in the DataFrame.")
            matching = True
            if getattr(row, column) < query[column][0] or getattr(row, column) > query[column][1]:
                matching = False
                break
        if matching :
            total_sum_count += row.Count
    return total_sum_count / wholeDataSize

def is_count():
    return False

if __name__ == "__main__":
    data = pd.DataFrame({
        'A': [1, 2, 3, 4, 5, 6, 7, 5, 9, 10],
        'B': [1, 2, 3, 4, 5, 6, 7, 2, 9, 10],
        'C' : [1, 2, 3, 4, 5, 6, 7, 2, 9, 10],
        'Count': [1, 1, 1, 1, 100, 1, 1, 1, 1, 1]
    })

    query = {
        'A': (1, 7),
        'B': (5, 10),
        'C': (2, 5)
    }

    print(query)
    result = approximate_R_for_query(data, None, None, query, wholeDataSize=data['Count'].sum())
    print("Result of the query:", result)
