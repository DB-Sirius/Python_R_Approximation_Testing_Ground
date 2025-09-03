import pandas as pd
import numpy as np
from sortedcontainers import SortedDict
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from utility_functions import get_value_within_bounds_from_metadata

def has_metadata():
    return False


def approximate_R_for_query(data, metadata_equal, metadata_inferior, query=None, metadata=None, wholeDataSize=0):
    data_len = len(data)
    if query is None:
        raise ValueError("Query must be provided with thresholds for each dimension.")

    proportions = []
    for column, (lower, upper) in query.items():
        if(upper < lower):
            return 0
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in the DataFrame.")

        within_threshold = get_value_within_bounds_from_metadata(metadata_inferior, column, lower, upper)
        if within_threshold == 0:
            return 0
        proportions.append(within_threshold / data_len)

    #print("proportions:", proportions)
    return np.prod(proportions)

#FIXME : Is availaible in utility_functions.py
def generate_inferior_metadata(data_clusterized):
    metadata = {}
    for cluster in data_clusterized:
        dimensions = cluster.columns.drop("Count")
        for dimension in dimensions:
            count_row = 0
            if dimension not in metadata:
                metadata[dimension] = SortedDict()
            values = sorted(cluster[dimension].unique())
            for value in values:
                count_row += len(cluster[cluster[dimension] == value])
                metadata[dimension][value] = count_row
                with open("metadata_test.csv", "a") as f:
                    f.write(f"{dimension},{value},{count_row}\n")
    return metadata

def generate_equal_metadata(data_clusterized):
    metadata = {}
    for cluster in data_clusterized:
        dimensions = cluster.columns.drop("Count")
        for dimension in dimensions:
            if dimension not in metadata:
                metadata[dimension] = SortedDict()
            values = sorted(cluster[dimension].unique())
            for value in values:
                count_row = len(cluster[cluster[dimension] == value])
                metadata[dimension][value] = count_row
                with open("metadata_test.csv", "a") as f:
                    f.write(f"{dimension},{value},{count_row}\n")
    return metadata

def is_count():
    return False

if __name__ == "__main__":
    data = pd.DataFrame({
        'A': [1, 2, 3, 4, 5, 6, 7, 5, 9, 10],
        'B': [1, 2, 3, 4, 5, 6, 7, 2, 9, 10],
        'Count': [1, 1, 1, 1, 100, 1, 1, 1, 1, 1]
    })

    query = {
        'A': (1, 10),
        'B': (5, 5),
    }

    metadata_equal = generate_equal_metadata((data, data))
    metadata_inferior = generate_inferior_metadata((data, data))
    result = approximate_R_for_query(data, metadata_equal, metadata_inferior, query)
    print("Result of the query:", result)

    real_result = len(data[
        (data['A'] >= query['A'][0]) & (data['A'] <= query['A'][1]) &
        (data['B'] >= query['B'][0]) & (data['B'] <= query['B'][1])
    ]) / len(data)

    print("Real result of the query:", real_result)