from sortedcontainers import SortedDict
from collections import defaultdict
import numpy as np

def get_value_within_bounds_from_metadata(metadata_inferior, dimension, lower, upper):
    dim_inferior = metadata_inferior[dimension]
    upper_idx = dim_inferior.bisect_right(upper) - 1 #Return the index of upperbound value
    lower_idx = dim_inferior.bisect_left(lower) #Return the position of lower bound value
    inferiorKeys = dim_inferior.keys()
    if upper_idx < 0: # If upper bound is less than the smallest value we return 0
        within_upper = 0
    else:
        upper_key = inferiorKeys[upper_idx] 
        within_upper = dim_inferior[upper_key]
    
    if lower_idx <= 0: #If lower bound is less than the smallest value we return 0
        below_lower = 0
    else:
        lower_key = inferiorKeys[lower_idx - 1] #We substract every value under the lower bound
        below_lower = dim_inferior[lower_key]

    return within_upper - below_lower

def generate_equal_metadata(cluster):
    metadata = defaultdict(dict)
    dimensions = cluster.columns.drop("Count")
    dimensions = cluster.columns.drop("id_row")

    for dimension in dimensions:
        value_counts = cluster[dimension].value_counts().sort_index()
        for value, count in value_counts.items():
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count)

    return dict(metadata)


def generate_inferior_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns.drop("Count")
    dimensions = cluster.columns.drop("id_row")

    for dimension in dimensions:
        value_counts = cluster[dimension].value_counts().sort_index()
        cum_count = 0
        dim_metadata = SortedDict()

        for value, count in sorted(value_counts.items()):
            cum_count += count
            dim_metadata[from_np_to_native(value)] = from_np_to_native(cum_count)

        metadata[dimension] = dim_metadata

    return metadata


def generate_equal_count_metadata(cluster):
    metadata = defaultdict(dict)
    dimensions = cluster.columns.drop("Count")
    dimensions = cluster.columns.drop("id_row")

    for dimension in dimensions:
        grouped = cluster.groupby(dimension)["Count"].sum().sort_index()
        for value, count in grouped.items():
            metadata[dimension][from_np_to_native(value)] = from_np_to_native(count)

    return dict(metadata)


def generate_inferior_count_metadata(cluster):
    metadata = {}
    dimensions = cluster.columns.drop("Count")
    dimensions = cluster.columns.drop("id_row")

    for dimension in dimensions:
        grouped = cluster.groupby(dimension)["Count"].sum().sort_index()
        cum_sum = 0
        dim_metadata = SortedDict()

        for value, count in sorted(grouped.items()):
            cum_sum += count
            dim_metadata[from_np_to_native(value)] = from_np_to_native(cum_sum)

        metadata[dimension] = dim_metadata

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
