from sortedcontainers import SortedDict
import numpy as np

def get_value_within_bounds_from_metadata(metadata_inferior, dimension, lower, upper):
    dim_inferior = metadata_inferior[dimension]
    upper_idx = dim_inferior.bisect_right(upper) - 1 #Return the index of upperbound value
    lower_idx = dim_inferior.bisect_left(lower) #Return the position of lower bound value
    if upper_idx < 0: # If upper bound is less than the smallest value we return 0
        within_upper = 0
    else:
        upper_key = dim_inferior.keys()[upper_idx] 
        within_upper = dim_inferior[upper_key]
    
    if lower_idx <= 0: #If lower bound is less than the smallest value we return 0
        below_lower = 0
    else:
        lower_key = dim_inferior.keys()[lower_idx - 1] #We substract every value under the lower bound
        below_lower = dim_inferior[lower_key]

    return within_upper - below_lower

def generate_equal_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns
    dimensions = dimensions.drop("Count")
    for dimension in dimensions:
        if dimension not in metadata:
            metadata[dimension] = {}
        values = sorted(cluster[dimension].unique())
        for value in values:
            count_row = len(cluster[cluster[dimension] == value])
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count_row)
            with open("metadata_test.csv", "a") as f:
                f.write(f"{dimension},{value},{count_row}\n")
    return metadata

def generate_inferior_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns.drop("Count")
    for dimension in dimensions:
        count_row = 0
        if dimension not in metadata:
            metadata[dimension] = SortedDict()
        values = sorted(cluster[dimension].unique())
        for value in values:
            count_row += len(cluster[cluster[dimension] == value])
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count_row)
            #with open("metadata_test.csv", "a") as f:
            #    f.write(f"{dimension},{value},{count_row}\n")
    return metadata


def generate_equal_count_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns
    dimensions = dimensions.drop("Count")
    for dimension in dimensions:
        if dimension not in metadata:
            metadata[dimension] = {}
        values = sorted(cluster[dimension].unique())
        for value in values:
            count_sum = cluster[cluster[dimension] == value]['Count'].sum()
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count_sum)
            with open("metadata_test.csv", "a") as f:
                f.write(f"{dimension},{value},{count_sum}\n")
    return metadata

def generate_inferior_count_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns.drop("Count")
    for dimension in dimensions:
        count_sum = 0
        if dimension not in metadata:
            metadata[dimension] = SortedDict()
        values = sorted(cluster[dimension].unique())
        for value in values:
            count_sum += cluster[cluster[dimension] == value]['Count'].sum()
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count_sum)
            with open("metadata_test_inferior.csv", "a") as f:
                f.write(f"{dimension},{value},{count_sum}\n")
    return metadata

def convert_keys_to_strings(d):
    return {f"{k[0]}__{k[1]}": v for k, v in d.items()}

def convert_keys_from_strings(d):
    return {tuple(k.split("__")): v for k, v in d.items()}

def cast_keys_to_float(d):
    return {float(k): v for k, v in d.items()}

def from_np_to_native(val):
    if isinstance(val, np.integer):
        return int(val)
    elif isinstance(val, np.floating):
        return float(val)
    return val