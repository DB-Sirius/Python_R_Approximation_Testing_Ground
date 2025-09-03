import pandas as pd
import itertools
import numpy as np
from sortedcontainers import SortedDict
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from utility_functions import get_value_within_bounds_from_metadata
from utility_functions import generate_equal_count_metadata
from utility_functions import generate_inferior_count_metadata


def approximate_R_for_query(data, metadata_equal, metadata_inferior, query=None, metadata=None, wholeDataSize=0):
    if query is None:
        raise ValueError("Query must be provided with thresholds for each dimension.")
    proportions = []
    for column, (lower, upper) in query.items():
        within_threshold = get_value_within_bounds_from_metadata(metadata_inferior, column, lower, upper)

        if within_threshold == 0:
            return 0
        proportions.append(within_threshold)

    return np.prod(proportions)


def has_metadata():
    return False

def is_count():
    return True

if __name__ == "__main__":
    # Create a small static database as a pandas DataFrame
    data = pd.DataFrame({
               'A': [1,2,3,4],
               'B': [0,0,0,0],
               'C': [0,0,0,0],
               'Count': [1,2,3,4]})

    # Define a query with lower and upper thresholds for each dimension
    query = {
         'A': (2,3),
    }
    # Call the function with the query
    metadata_equal = generate_equal_count_metadata(data_clusterized=[data])
    metadata_inferior = generate_inferior_count_metadata(data_clusterized=[data])
    result = approximate_R_for_query(data, metadata_equal,metadata_inferior, query,wholeDataSize=data['Count'].sum())
    print(query)
    print("Result of the query:", result)
    # Compute the R value for each dimension using pandas filtering
    R_values = []
    for dimension, (lower, upper) in query.items():
        # Filter rows within the thresholds for the current dimension
        filtered_rows = data[(data[dimension] >= lower) & (data[dimension] <= upper)]
        # Compute the proportion of rows within the thresholds
        R_dimension = filtered_rows['Count'].sum() / data['Count'].sum()
        R_values.append(R_dimension)
    
    # Compute the product of R values
    R_product = np.prod(R_values)
    print("Product of R values for the query:", R_product)
