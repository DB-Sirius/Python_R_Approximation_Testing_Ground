import pandas as pd
import itertools
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
import bisect as bisect
import logging
from utility_functions import get_value_within_bounds_from_metadata, generate_equal_count_metadata, generate_inferior_count_metadata

def has_metadata():
    return True

def generate_metadata(data,lowerbound=0.5, upperbound=2):
    # Get all column names (dimensions)
    dimensions = data.columns
    # Remove the column named "count" from dimensions if it exists
    dimensions = [dim for dim in dimensions if (dim.lower()) != "count"]
    metadata = dict()

    # Calculate and print the size of itertools.combinations(dimensions, 2)
    cpt = 0
    cpt_test = 1
    # Iterate over all possible pairs of dimensions
    for dim1, dim2 in itertools.combinations(dimensions, 2):
        cpt += 1
        unique_dim1 = data[dim1].unique()
        unique_dim2 = data[dim2].unique()

        # Iterate over all possible pairs of values for the two dimensions
        for val1, val2 in itertools.product(unique_dim1, unique_dim2):
            # Calculate the joint probability P(Dim1=val1, Dim2=val2)
            d1_inter_d2 = data[(data[dim1] == val1) & (data[dim2] == val2)]['Count'].sum()
            prob_1_k_2 = d1_inter_d2 / data[(data[dim2] == val2)]['Count'].sum()
            prob_1 = data[(data[dim1] == val1)]['Count'].sum() / data['Count'].sum()
            if prob_1 > 0 :
                dependance_prob = prob_1_k_2 / prob_1
            else:
                dependance_prob = 0

            # Print the result
            #print(f"Lift of {dim1}={val1} on {dim2}={val2}: {dependance_prob}")
            #print("dependance prob : ", dependance_prob, " for ", dim1, " = ", val1, " and ", dim2, " = ", val2)
            
            if(dependance_prob <= lowerbound or dependance_prob >= upperbound):
                cpt_test += 1
                metadata[(dim1, val1, dim2, val2)] = d1_inter_d2
    #print("Number of pair saved in metadata : ", len(metadata))
    #print(metadata)
    #input("Press enter to continue")
    return metadata

def approximate_R_method1(data, metadata, d1, d2, v1, v2):
    if(metadata.get((d1,v1,d2,v2)) == None):
        #print(f"Approximate R for {dim1}={val1} and {dim2}={val2}: {(len(data[(data[d1] == v1)]) / len(data)) * (len(data[(data[d2] == v2)]) / len(data))}")
        return (len(data[(data[d1] == v1)]) / len(data)) * (len(data[(data[d2] == v2)]) / len(data))
    else:
        #print(f"Value of R for {dim1}={val1} and {dim2}={val2}: {metadata[(d1, v1, d2, v2)]}")
        return metadata[(d1, v1, d2, v2)]
    
def approximate_R_for_query(data, metadata_equal, metadata_inferior, query, metadata, wholeDataSize=0):
    #value_count_per_dimensions = {}

    # Reorder the dimensions of the query to match the order of the dimensions in the database
    query = {key: query[key] for key in data.columns if key in query}

    dimensions = list(query.keys())


    # Create a database to store the sum of the count of rows for each value of each dimension
    #for dimension in dimensions:
    #    unique_values = data[dimension].unique()
    #    for value in unique_values:
    #        count = data[data[dimension] == value]['Count'].sum()
    #        value_count_per_dimensions[(dimension, value)] = count

    #value_count_per_dimensions = dict(sorted(value_count_per_dimensions.items(), key=lambda x: (x[0][0], x[0][1])))

    dimensions_values = []
    for dimension in dimensions:
        values = data[dimension].unique()
        dimensions_values.append(tuple(values))
    # Sort the values for each dimension in ascending order
    for i in range(len(dimensions_values)):
        dimensions_values[i] = tuple(sorted(dimensions_values[i]))

    #print(list(list_products(len(dimensions)-1, dimensions_values, query)))

    R_approx = 0
    #For all possible products of values for the dimensions in the query we check if a metadata is present
    #products_dimensions = list_products_numpy(dimensions_values, query)
    products_dimensions = list_products(len(dimensions)-1, dimensions_values, query)
    cpt_product = 0
    for product in products_dimensions: 
        cpt_product += 1
        product = list(product)
        product_initial = product.copy()
        metadata_found = []
        # We search for each pair of dimensions if a metadata is stored 
        for i in range(len(product)): 
            for j in range(i + 1, len(product)):
                metadata_value = metadata.get((list(query.keys())[i], product[i], list(query.keys())[j], product[j]))
                if(metadata_value != None):
                    metadata_found.append((i, j, metadata_value))
                    logging.debug(f"Metadata found for {list(query.keys())[i]} = {product[i]} and {list(query.keys())[j]} = {product[j]} : {metadata_value}")
        metadata_found = sorted(metadata_found, key=lambda x: x[2], reverse=True) # We sort the metadatas found in ascending order to prioritise negative relations
        modified_dimensions = []
        for(i, j, metadata_value) in metadata_found:
            # We verifiy that the dimensions are not already modified
            if(i not in modified_dimensions and j not in modified_dimensions): 
                #print(metadata_found)
                # We replace the first member b the metadata value stored and the second one by 1
                product[i] = metadata_value / wholeDataSize
                product[j] = 1
                modified_dimensions.append(i)
                modified_dimensions.append(j)
            #else :
                # If the dimensions are already modified we replace the second one by 1
                # !! Not all implications of this method are tested, it seems that since the metadata are sorted in ascending order, putting the second dimension to 1 is always an amelioration but needs further analysis
                # product[j] = 1
                # modified_dimensions.append(j)
        for i in range(len(product)):
               if(i not in modified_dimensions):
                   logging.debug(f"Value count for {list(query.keys())[i]} = {product[i]}, count: {metadata_equal[list(query.keys())[i]][product[i]]}, wholeDataSize: {wholeDataSize}, product: {product[i] / wholeDataSize}")
                   #product[i] = value_count_per_dimensions.get(((list(query.keys())[i]), product[i])) / wholeDataSize
                   #print("Value count for ", list(query.keys())[i], " = ", product[i], ", count: ", metadata_equal.get(((list(query.keys())[i]), product[i])), ", wholeDataSize: ", wholeDataSize, ", product: ", product[i] / wholeDataSize)
                   product[i] = metadata_equal[list(query.keys())[i]][product[i]] / wholeDataSize
        #Debugging value calculated to evaluate the effect of the metadatas
        #if(logging.getLogger().isEnabledFor(logging.DEBUG)):
        #    for i in range(len(product)):
                #product_initial[i] = value_count_per_dimensions.get(((list(query.keys())[i]), product_initial[i])) / wholeDataSize
                #product_initial[i] = metadata_equal.get(((list(query.keys())[i]), product_initial[i])) / wholeDataSize 
                #logging.debug(f"Product initial: {product_initial}, product result: {np.prod(product)}")
        #logging.debug(f"Product: {product}, product result: {np.prod(product)}")
        R_approx += np.prod(product)
    return R_approx
                    
    
def list_products(dims, dimensions_values, query):
  if dims<0:
    yield ()
    return
  for outer in list_products(dims - 1, dimensions_values, query):
    dimension_keys = list(query.keys())
    start = bisect.bisect_left(dimensions_values[dims], query[list(dimension_keys)[dims]][0]) # Get smallest value within query range
    stop = bisect.bisect_right(dimensions_values[dims], query[list(dimension_keys)[dims]][1]) # Get biggest value within query range
    for inner in range(start, stop):
        yield outer + (dimensions_values[dims][inner],)

def list_products_numpy(dimensions_values, query):
    # Pre-slice each dimension using boolean masks
    sliced_dimensions = []
    dimension_keys = list(query.keys())

    for i, key in enumerate(dimension_keys):
        values = np.array(dimensions_values[i])
        low, high = query[key]
        mask = (values >= low) & (values <= high)
        sliced_dimensions.append(values[mask])

    # If any dimension has no valid values, early exit
    if any(len(arr) == 0 for arr in sliced_dimensions):
        return iter([])  # Empty iterator

    # Create meshgrid and flatten
    grids = np.meshgrid(*sliced_dimensions, indexing='ij')
    stacked = np.stack(grids, axis=-1).reshape(-1, len(sliced_dimensions))

    # Yield rows one by one
    for row in stacked:
        yield tuple(row)

def generate_equal_count_metadata(data_clusterized):
    metadata = {}
    for cluster in data_clusterized:
        dimensions = cluster.columns
        dimensions = dimensions.drop("Count")
        for dimension in dimensions:
            values = sorted(cluster[dimension].unique())
            for value in values:
                count_sum = cluster[cluster[dimension] == value]['Count'].sum()
                metadata[(dimension, value)] = count_sum
                with open("metadata_test.csv", "a") as f:
                    f.write(f"{dimension},{value},{count_sum}\n")
    return metadata

def is_count():
    return True



name = "treshold_with_count_method"

if __name__ == "__main__":
    # Create a small static database as a pandas DataFrame
    data = pd.DataFrame({
        'A': [1, 1, 2, 2],
        'B': [1, 2, 1, 2],
        'Count': [2, 3, 1, 4]  # Different counts for each row
    })
    query = {'A': (1, 1), 'B': (1, 1)}
    #print(list(query.keys())[0])
    metadata_inferior = generate_inferior_count_metadata(df)
    metadata_equal = generate_equal_count_metadata(df)
    metadata = generate_metadata(data)
    metadata_equal = generate_equal_count_metadata(data_clusterized=[data])
    result = approximate_R_for_query(data, metadata_equal, query, metadata, data['Count'].sum())
    print("Result of the query:", result)
