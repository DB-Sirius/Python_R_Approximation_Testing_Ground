import pandas as pd
import itertools
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

def has_metadata():
    return False

def approximate_R_for_query(data, metadata_equal, metadata_inferior, query=None, metadata=None, wholeDataSize=0):
    #print("Query :" , query)
    #print("Cluster :\n", data)
    """
    For a given query with lower and upper thresholds on each dimension of the database,
    return the product of the proportion of rows that are within those thresholds for each dimension.

    Parameters:
        data (pd.DataFrame): The input DataFrame.
        query (dict): A dictionary where keys are column names and values are tuples of (lower_threshold, upper_threshold).

    Returns:
        float: The product of proportions of rows within the thresholds for each dimension.
    """
    if query is None:
        raise ValueError("Query must be provided with thresholds for each dimension.3")
    data_modified = data.copy()
    for constraint in query:
        data_modified = data_modified[(data_modified[constraint] >= query[constraint][0]) & (data_modified[constraint] <= query[constraint][1])]
    #print("Result", len(data_modified))
    return data_modified["Count"].sum() / wholeDataSize

def is_count():
    return True

if __name__ == "__main__":
    # Create a small static database as a pandas DataFrame
    data = pd.DataFrame({
       'A': [1, 2, 3, 4, 5],
        'B': [5, 4, 3, 2, 1],
        'C': [2, 3, 4, 5, 6]
    })

    # Define a query with lower and upper thresholds for each dimension
    query = {
        'A': (1, 3),
        'B': (2, 5),
        'C': (3, 6)
    }
    # Call the function with the query
    result = approximate_R_for_query(data, query)
    print(query)
    print("Result of the query:", result)

