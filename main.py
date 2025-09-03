import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
import os
import treshold_method as treshold_method
import original_method as original_method
import realR_method as realR_method
import count_method as count_method
import treshold_with_count_method as treshold_with_count_method
import regression_method as regression_method
import regression_with_count_method as regression_with_count_method
import bruteforce_method as bruteforce_method
import csv
import argparse
import json as json
import logging
import time as time
from datetime import datetime
from sortedcontainers import SortedDict
import utility_functions
from collections import namedtuple
import math as math
from utility_functions import get_value_within_bounds_from_metadata


MetadataByType = namedtuple("MetadataByType", ["equal", "equal_count", "inferior", "inferior_count"])

DATA_LEN_COUNT_METHOD_G = 0
EPSILON = 0.8



def generate_queries(data , number_queries = 100, dimensions = None, nb_dimensions_queries = "all", forced_dimensions = [], ignored_dimensions = []):
    """
    Generate random queries for the given data.
    Each query consists of a dictionary where keys are column names and values are tuples of (lower_threshold, upper_threshold).
    dimensions: List of dimensions to consider for the queries, queries will select all dimensions otherwise.
    """
  
    queries = []
    if(dimensions.all() == None):
        dimensions = data.columns
    dimensions = list(dimensions)  # Convert to a list to allow modification

    for ignored_dimension in ignored_dimensions:
        if(ignored_dimension in data.columns):
            data = data.drop(columns=[ignored_dimension])
        if(ignored_dimension in dimensions):  # Remove ignored dimensions if they exist
            dimensions.remove(ignored_dimension)

    dimensions.remove('Count')  # Remove the 'Count' column if present
    if "id_row" in dimensions:  # Remove 'id_row' if it exists
        dimensions.remove("id_row")
    unique_values = {}
    for dimension in dimensions:
        unique_values[dimension] = data[dimension].unique()
    cpt_queries = 0
    for _ in range(number_queries):
        query = {}
        # Randomly select the number of dimensions for the query
        if nb_dimensions_queries == "all":
            probabilities = [(1 / (i*i*i)) for i in range(2,len(dimensions)+1)] # Inverse of the index to favor small number of dimensions
            probabilities = probabilities[:len(dimensions)] / np.sum(probabilities)  # Normalize probabilities
            num_dimensions = np.random.choice(range(2, len(dimensions)+1), p=probabilities)
        else :
            num_dimensions = int(nb_dimensions_queries)
        
        num_dimensions = num_dimensions - len(forced_dimensions)  # Adjust number of dimensions by removing forced dimensions

        restant_dimensions = [dim for dim in dimensions if dim not in forced_dimensions]
    
        selected_dimensions = sorted(np.random.choice(restant_dimensions, num_dimensions, replace=False))
        
        selected_dimensions += forced_dimensions  # Add forced dimensions to the selected dimensions

        #FIXME : Should be cleaner

        for dim in selected_dimensions:
            values = unique_values[dim]
            if(len(values) == 2):
                lower_threshold = np.random.choice(values, 1)[0]
                upper_threshold = lower_threshold
            else :
                # Randomly select two unique values as thresholds
                lower_threshold, upper_threshold = np.random.choice(data[dim], 2, replace=False)
                if lower_threshold > upper_threshold:
                    lower_threshold, upper_threshold = upper_threshold, lower_threshold
            query[dim] = (lower_threshold, upper_threshold)
        queries.append(query)
        cpt_queries += 1
        print("Queries number", cpt_queries, "/", number_queries, "generated.")
    return queries

'''
def tensorize(data):
    """
    Convert the data into a tensor format.
    Each dimension of the tensor corresponds to a column in the data.
    """
    dimensions = data.columns
    tensor_shape = tuple(len(data[dim].unique()) for dim in dimensions)
    tensor = np.zeros(tensor_shape)

    for index, row in data.iterrows():
        indices = tuple(row[dim] for dim in dimensions)
        tensor[indices] += 1

    return tensor
'''
#FIXME : This function was defined twice, remove this one once verified that the right one was the other one

def clusterize(data, clusters_number = 50):
    """
    Divide the data into multiple clusters (datasets) and return them.
    Each cluster is a subset of the original data.
    """
    clusters = []
    data_length = len(data)
    cluster_size = data_length // clusters_number

    for i in range(clusters_number):
        cluster = data.iloc[i * cluster_size:(i + 1) * cluster_size]
        clusters.append(cluster)
    logging.debug("Discarded: %s", data.iloc[clusters_number * cluster_size:])
    return clusters

def tensorize(data):
    """
    Convert the data into a tensor format.
    Each dimension of the tensor corresponds to a column in the data.
    """
    tensor = tensor = data.groupby(list(data.columns)).size().reset_index(name='Count')
    return tensor


#Not in use yet
def Exponential_Sampling(cluster_Rs, N):
    """
    Perform exponential sampling to select N clusters based on their R values.
    Clusters with higher R values are more likely to be selected.
    
    Parameters:
    - cluster_Rs: A dictionary where keys are cluster indices and values are their R values.
    - N: Number of clusters to select.
    
    Returns:
    - A list of selected cluster indices.
    """
    # Convert R values to probabilities using exponential mechanism
    R_values = np.array(list(cluster_Rs.values()))
    R_values_n = (R_values - np.mean(R_values)) / np.std(R_values) #TEMPORARY FIXE
    exp_weights = np.exp(R_values_n)  # Exponential weights
    probabilities = exp_weights / np.sum(exp_weights)  # Normalize to get probabilities

    cpt = 0
    # Perform random sampling based on probabilities
    cluster_indices = list(cluster_Rs.keys())
    selected_clusters = np.random.choice(cluster_indices, size=N, replace=False, p=probabilities)
    return selected_clusters


def Probability_Sampling(cluster_Rs, N):
    """
    Perform sampling to select N clusters based on their R values.
    Clusters with higher R values are more likely to be selected.
    
    Parameters:
    - cluster_Rs: A dictionary where keys are cluster indices and values are their R values.
    - N: Number of clusters to select.
    
    Returns:
    - A list of selected cluster indices.
    """
    # Convert R values to probabilities using exponential mechanism
    R_values = np.array(list(cluster_Rs.values()))
    probabilities = R_values / np.sum(R_values)  # Normalize to get probabilities
    # Perform random sampling based on probabilities
    cluster_indices = list(cluster_Rs.keys())
    non_zero_R = np.count_nonzero(R_values)
    if(non_zero_R < N):
        N = non_zero_R
    #for indice in cluster_indices :
        #logging.debug("Cluster indices %s probability : %s", indice, probabilities[indice])
    selected_clusters = np.random.choice(cluster_indices, size=N, replace=True, p=probabilities)
    selected_clusters_probability = []
    for selected_cluster in selected_clusters:
        selected_clusters_probability.append(probabilities[selected_cluster])
    #logging.debug("Selected cluster probabilities: %s", selected_clusters_probability)
    return selected_clusters, selected_clusters_probability

def run_query_sum(query, data):
    """
    Run a query on the data and return the result.
    The query is a dictionary where keys are column names and values are tuples of (lower_threshold, upper_threshold).
    """
    data_modified = data.copy()
    for constraint in query:
        data_modified = data_modified[(data_modified[constraint] >= query[constraint][0]) & (data_modified[constraint] <= query[constraint][1])]
        sum_counts = data_modified['Count'].sum()
    return sum_counts

def HHEstimator(clusters_probabilities, selected_clusters,query_cluster_results, clusters_Rs,deltaR, minR_list):
    use_minR = True
    cluster_number = len(selected_clusters)
    sum = 0
    cpt = 0
    sensitivities_clusters = []
    for cluster in selected_clusters:
        if(use_minR == True):
            deltaR = minR_list[cpt]
        sensitivities_clusters.append(HHE_sensitivity(query_cluster_results[cpt], deltaR, clusters_Rs[cpt], clusters_probabilities[cpt]))
        cpt +=1 
    sensitivity_avg = np.mean(sensitivities_clusters)
    cpt = 0

    for cluster in selected_clusters:
        dp_noise = np.random.laplace(loc=0.0, scale=((2*sensitivity_avg)/ EPSILON))
        #FIXME : Noise removed for testing purposes
        #dp_noise = 0
        #print("R", clusters_Rs[cpt],"Query_result",query_cluster_results[cpt],"Probability :", clusters_probabilities[cpt],"MinR :",deltaR,"Sensitivity : ", sensitivity,"Value :",query_cluster_results[cpt] / clusters_probabilities[cpt], " Noise : ", dp_noise, "Percentage Noise", dp_noise / (query_cluster_results[cpt] / clusters_probabilities[cpt])*100)
        sum+= int(int(int(query_cluster_results[cpt]) / clusters_probabilities[cpt]) + int(dp_noise))
        logging.debug("Cluster %s: R = %s, Result = %s, Probability = %s, Adjusted value = %s", cluster, clusters_probabilities[cpt], query_cluster_results[cpt], clusters_probabilities[cpt], query_cluster_results[cpt] / clusters_probabilities[cpt])
        cpt += 1
    #input("Press a key to continue.")
    logging.debug("Sum of adjusted values: %s, returned estimation : %s", sum, sum / cluster_number)
    return sum / cluster_number

def HHE_sensitivity(query_result, deltaR, R, probability):
    #FIXME : Need to use only int to avoid buffer overflow
    print("DeltaR :", deltaR, "R :", R, "Query result :", query_result, "Probability :", probability)
    if(R!=0):
        LSe = max(((query_result * deltaR) / R), (1/ probability))
    else :
        LSe = 1/probability
    if(LSe > 1000):
        LSe = int(LSe)
    print("LSe :", LSe)
    beta = EPSILON/(2 * math.log(2/0.001))
    smooth = math.exp(-beta) * LSe
    if(smooth < 1000):
        k = 2
        smooth_after = math.exp(-beta * k) * k*LSe
        while(smooth<smooth_after):
            k+=1
            smooth = smooth_after
            smooth_after = math.exp(-beta * k) * k*LSe
    else:
        smooth = int(smooth)
        k = 2
        smooth_after = int(math.exp(-beta * k) * k*LSe)
        while(smooth<smooth_after):
            k+=1
            smooth = smooth_after
            smooth_after = int(math.exp(-beta * k) * k*LSe)
    print("Smooth value :", smooth)
    input("Press a key to continue.")
    return smooth 

def get_clustersMinR(metadata_inferior_cluster, query, datalength):
    minR_list = []
    for i in range(0, len(metadata_inferior_cluster)):
        min_R = 2
        for column, (lower, upper) in query.items():
            #FIXME : Datalength should be different with the method that use the count
            Rd = get_value_within_bounds_from_metadata(metadata_inferior_cluster[i], column, lower, upper)/datalength
            if(Rd < min_R):
                min_R = Rd
        minR_list.append(min_R)
    return minR_list


def approximate_query_result(data_clusterized, metadata_clusters, metadata_value, query, method, repetition = 1):
    cpt_cluster = 0
    querie_cluster_R = {} 
    if(method.is_count() == True):
        #print("Equal metadata :", metadata_value.equal_count)
        equal_metadata_list = metadata_value.equal_count
        inferior_metadata_list = metadata_value.inferior_count
    else :
        equal_metadata_list = metadata_value.equal
        inferior_metadata_list = metadata_value.inferior
    if(method.has_metadata()):
        metadata_clusters_method = metadata_clusters[method.__name__]
    else:
        metadata_clusters_method = [None] * len(data_clusterized)

    for cluster in data_clusterized:
        logging.debug(f"Treating cluster number {cpt_cluster}")
        equal_metadata = equal_metadata_list[cpt_cluster]
        inferior_metadata = inferior_metadata_list[cpt_cluster]
      #input("Press a key to continnue.")
        R = method.approximate_R_for_query(cluster, equal_metadata, inferior_metadata, query, metadata_clusters_method[cpt_cluster], DATA_LEN_COUNT_METHOD_G)
        querie_cluster_R[cpt_cluster] = R
        #FIXME : Commented to not mess with computation times.
        '''
        if(R > 1):
            print(method.__name__)
            print(querie_cluster_R)
            print("R", R)
            print("Error R > 1")
            print(cluster)
            print(query)
            #input("Press a key to continue")
        ''' 
        cpt_cluster += 1
    
    result = 0
    # Perform sampling multiple time to reduce variance during testing
    #logging.debug(querie_cluster_R)
    logging.debug("Methode: %s - R values: %s", method.__name__, querie_cluster_R)
    result_list = []
    if(sum(querie_cluster_R.values()) == 0):
        return 0, [0] * repetition  # If all R values are zero, return 0 for all repetitions
    for i in range(repetition):
            selected_clusters, selected_clusters_probabilities = Probability_Sampling(querie_cluster_R, 5) #Sampling rate
            querie_cluster_results = []
            for selected_cluster in selected_clusters:
                querie_cluster_results.append(run_query_sum(query, data_clusterized[selected_cluster]))   
            #logging.debug(selected_clusters_probabilities)
            data_len = data_clusterized[selected_clusters[0]].shape[0]  #FIXME : Should be different when the method uses the count
            data_nb_dimensions = len(data_clusterized[selected_clusters[0]].columns) - 1  # Exclude 'Count' column
            deltaR = 1 - (1 - ((1/data_len)**data_nb_dimensions))  # Delta R value for the query
            minR_list = get_clustersMinR(inferior_metadata_list, query, data_len)
            result_i = HHEstimator(selected_clusters_probabilities, selected_clusters, querie_cluster_results,querie_cluster_R,deltaR, minR_list)
            result += int(result_i)
            result_list.append(result_i)
    result = result / repetition
    return result, result_list

def format_value(value):
    """
    Format a value to have a maximum of 2 decimal places, or 4 if the number is smaller than 0.01.
    """
    if value == 0:
        return 0
    if 0 < abs(value) < 0.01 :
        return f"{value:.4f}"
    else:
        return f"{value:.2f}"
        
def process_queries_and_save_results(data, queries, methods, file_path, clusterized_data, metadata_clusters, metadata_value, cluster_number, repetition=1, result_name="results"):
    """
    Process queries for multiple methods, calculate results, errors, and save them to a CSV file.

    Parameters:
    - data: The original dataset.
    - queries: List of queries to process.
    - methods: Tuple of methods to evaluate (e.g., (method1, method2)).
    - file_path: Path to the dataset file.
    - clusterized_data: Clustered data for approximation.
    - metadata_clusters: Metadata for each cluster.
    - cluster_number: Number of clusters.
    """
    results = {method.__name__: [] for method in methods}
    errors = {method.__name__: [] for method in methods}
    percentage_errors = {method.__name__: [] for method in methods}
    calculation_time = {method.__name__: [] for method in methods}


    sum_result_real = 0
    nb_queries = len(queries)

    # Open a CSV file to save the results
    csv_file_name = "results/" + result_name
    with open(csv_file_name, mode="w", newline="") as file:
        writer = csv.writer(file)
        # Write the header row
        header = ["Query", "Real Result"] + [
            f"{method.__name__} Result" for method in methods
        ] + [
            f"{method.__name__} Error" for method in methods
        ] + [
            f"{method.__name__} Percentage Error" for method in methods
        ] + [
            f"{method.__name__} Calculation Time (seconds)" for method in methods
        ]
        writer.writerow(header)
        cpt_queries = 0


                

        # Process each query
        for query in queries:
            print("Processing query:", query)
            #Get value of the real result of the query to evaluate error
            result_real = run_query_sum(query, data)
            sum_result_real += result_real

            method_results = {}
            method_errors = {}
            method_percentage_errors = {}
            method_time = {}          

            for method in methods:
                if(method.__name__ == "bruteforce_method"):
                    start_time_computation_of_R = time.time()
                    total_count = 0
                    for cluster in clusterized_data:
                        for row in cluster.itertuples():
                            answers_query = True
                            for column in query.keys():
                                if(getattr(row, column) < query[column][0] or getattr(row, column) > query[column][1]):
                                    answers_query = False
                                    break
                            if(answers_query == True):
                                total_count += row.Count
                    result = total_count
                    result_list = [total_count] * repetition  # Repeat the result for consistency
                    end_time_computation_of_R = time.time()
                else : 
                    #input("Press enter to continue with method: " + method.__name__)
                    start_time_computation_of_R = time.time()
                    result, result_list = approximate_query_result(
                        clusterized_data, metadata_clusters, metadata_value, query, method, repetition
                    )
                    end_time_computation_of_R = time.time()
                calculation_time[method.__name__].append(
                    end_time_computation_of_R - start_time_computation_of_R
                )
                method_results[method.__name__] = []
                method_errors[method.__name__] = []
                method_percentage_errors[method.__name__] = []
                method_time[method.__name__] = []

                for result in result_list:
                    method_results[method.__name__].append(result)
                    error = abs(result - result_real)
                    percentage_error = (
                        (error / result_real) * 100 if result_real != 0 else 0
                    )
                    method_errors[method.__name__].append(error)
                    #if(percentage_error > 500): #Capping percentage error to avoid skewing the result too hard
                    #    percentage_error = 500
                    method_percentage_errors[method.__name__].append(percentage_error)

                    # Append results to the respective lists
                    results[method.__name__].append(result)
                    errors[method.__name__].append(error)
                    percentage_errors[method.__name__].append(percentage_error)
                    method_time[method.__name__].append(
                        end_time_computation_of_R - start_time_computation_of_R)
                #if(error > 100000):
                    #input("Error gigantic")

            # Format the results for saving
            for cpt in range(0, len(result_list)):
                formatted_results = [
                    format_value(method_results[method.__name__][cpt]) for method in methods
                ]
                formatted_errors = [
                    format_value(method_errors[method.__name__][cpt]) for method in methods
                ]
                formatted_percentage_errors = [
                    format_value(method_percentage_errors[method.__name__][cpt])
                    for method in methods
                ]
                formatted_time = [
                    method_time[method.__name__][cpt]
                    for method in methods
                ]

                # Convert query values to standard Python types for better readability
                readable_query = {
                    key: (int(value[0]), int(value[1]))
                    if isinstance(value[0], np.int64) and isinstance(value[1], np.int64)
                    else value
                    for key, value in query.items()
                }

                # Save the results to the CSV file
                writer.writerow(
                    [readable_query, format_value(result_real)]
                    + formatted_results
                    + formatted_errors
                    + formatted_percentage_errors
                    + formatted_time
                )
            cpt_queries += 1
            print("Query number", cpt_queries, "/", nb_queries, "processed.")

    # Rename the CSV file to include summary results
    database_name = os.path.splitext(os.path.basename(file_path))[0]
    error_difference = format_value(
        np.mean(errors[methods[0].__name__])
        - np.mean(errors[methods[1].__name__])
    )

    # Calculate and save summary results
    average_real_value = sum_result_real / nb_queries
    with open(csv_file_name, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([])  # Add an empty row for separation
        writer.writerow(["Summary Results"])
        writer.writerow(["Average Real Value of Queries", average_real_value])

        for method in methods:
            writer.writerow([f"{method.__name__} Method"])
            writer.writerow(["Average Error", np.mean(errors[method.__name__])])
            writer.writerow(["Variance of Error", np.var(errors[method.__name__])])
            writer.writerow(
                [
                    "Average Percentage Error (%)",
                    np.mean(percentage_errors[method.__name__]),
                ]
            )
            writer.writerow(["Maximum Error", np.max(errors[method.__name__])])
            writer.writerow(["Average Calculation Time per Query (seconds)", np.mean(calculation_time[method.__name__])])
            writer.writerow([])

    # Print results to the terminal
    print(f"\nAverage Real Value of Queries: {average_real_value}")
    for method in methods:
        print(f"\n{method.__name__} Method:")
        print(f"Average Error: {np.mean(errors[method.__name__])}")
        print(f"Variance of Error: {np.var(errors[method.__name__])}")
        print(
            f"Average Percentage Error: {np.mean(percentage_errors[method.__name__])}%"
        )
        print(f"Maximum Error: {np.max(errors[method.__name__])}")
        print(f"Average calculation time per queries (seconds): {np.mean(calculation_time[method.__name__])}")
    print("Results saved to:", csv_file_name)

def manage_metadata(data_clusterized, methods, cluster_number, file_path, lowerbound=0.5, upperbound=1.5, force_metadata=False):
    metadata_clusters_by_method = {}
    database_name = os.path.splitext(os.path.basename(file_path))[0]

    if not os.path.exists("metadata"):
        os.makedirs("metadata")

    # Step 1: Initialize dicts for each type
    metadata_equal = {}
    metadata_equal_count = {}
    metadata_inferior = {}
    metadata_inferior_count = {}

    for cluster_index, cluster in enumerate(data_clusterized):
        start_time = time.time()
        metadata_dir = f"metadata/{database_name}"
        os.makedirs(metadata_dir, exist_ok=True)

        # --- Equal metadata ---
        path = f"{metadata_dir}/equal_metadata"
        os.makedirs(path, exist_ok=True)
        metadata_file = f"{path}/cluster_{cluster_index}.json"
        if not os.path.exists(metadata_file) or force_metadata:
            equal_metadata = utility_functions.generate_equal_metadata(cluster)
            print(f"Generating equal metadata for cluster {cluster_index}...")
            with open(metadata_file, 'w') as f:
                json.dump(equal_metadata, f, indent=4)
        else:
            print(f"Loading existing equal metadata for cluster {cluster_index}...")
            with open(metadata_file, 'r') as f:
                raw = json.load(f)
                equal_metadata = {dim: utility_functions.cast_keys_to_float(vals) for dim, vals in raw.items()}
        metadata_equal[cluster_index] = equal_metadata

        # --- Equal count metadata ---
        path = f"{metadata_dir}/equal_count_metadata"
        os.makedirs(path, exist_ok=True)
        metadata_file = f"{path}/cluster_{cluster_index}.json"
        if not os.path.exists(metadata_file) or force_metadata:
            equal_count_metadata = utility_functions.generate_equal_count_metadata(cluster)
            print(f"Generating equal count metadata for cluster {cluster_index}...")
            with open(metadata_file, 'w') as f:
                json.dump(equal_count_metadata, f, indent=4)
        else:
            print(f"Loading existing equal count metadata for cluster {cluster_index}...")
            with open(metadata_file, 'r') as f:
                raw = json.load(f)
                equal_count_metadata = {dim: utility_functions.cast_keys_to_float(vals) for dim, vals in raw.items()}
        metadata_equal_count[cluster_index] = equal_count_metadata

        # --- Inferior metadata ---
        path = f"{metadata_dir}/inferior_metadata"
        os.makedirs(path, exist_ok=True)
        metadata_file = f"{path}/cluster_{cluster_index}.json"
        if not os.path.exists(metadata_file) or force_metadata:
            inferior_metadata = utility_functions.generate_inferior_metadata(cluster)
            print(f"Generating inferior metadata for cluster {cluster_index}...")
            with open(metadata_file, 'w') as f:
                json.dump(inferior_metadata, f, indent=4)
        else:
            print(f"Loading existing inferior metadata for cluster {cluster_index}...")
            with open(metadata_file, 'r') as f:
                raw = json.load(f)
                inferior_metadata = {
                    dim: SortedDict(utility_functions.cast_keys_to_float(vals)) for dim, vals in raw.items()
                }
        metadata_inferior[cluster_index] = inferior_metadata

        # --- Inferior count metadata ---
        path = f"{metadata_dir}/inferior_count_metadata"
        os.makedirs(path, exist_ok=True)
        metadata_file = f"{path}/cluster_{cluster_index}.json"
        if not os.path.exists(metadata_file) or force_metadata:
            inferior_count_metadata = utility_functions.generate_inferior_count_metadata(cluster)
            print(f"Generating inferior count metadata for cluster {cluster_index}...")
            with open(metadata_file, 'w') as f:
                json.dump(inferior_count_metadata, f, indent=4)
        else:
            print(f"Loading existing inferior count metadata for cluster {cluster_index}...")
            with open(metadata_file, 'r') as f:
                raw = json.load(f)
                inferior_count_metadata = {
                    dim: SortedDict(utility_functions.cast_keys_to_float(vals)) for dim, vals in raw.items()
                }
        metadata_inferior_count[cluster_index] = inferior_count_metadata
        time_to_generate_one_cluster = (time.time() - start_time) / 60
        expected_remaining_time = time_to_generate_one_cluster * (cluster_number - cluster_index - 1)
        print(f"Cluster {cluster_index + 1}/{cluster_number} processed in {time_to_generate_one_cluster:.2f} minutes,"f"expected remaining time: {expected_remaining_time:.2f} minutes.")
    # Step 2: Handle method-based metadata as usual
    for method in methods:
        if method.has_metadata():
            metadata_clusters = {}
            metadata_dir = f"metadata/{database_name}/{cluster_number}/{method.__name__}"
            if force_metadata or not os.path.exists(metadata_dir):
                print("Generating metadata for method:", method.__name__)
                starting_time_method = time.time()
                for cluster_index, cluster in enumerate(data_clusterized):
                    start = time.time()
                    metadata_file = f"{metadata_dir}/cluster_{cluster_index}.npy"
                    if method.name in ["regression_method", "regression_with_count_method"]:
                        lowerbound = -0.5
                        upperbound = 0.5
                    metadata = method.generate_metadata(cluster, lowerbound=lowerbound, upperbound=upperbound)
                    metadata_clusters[cluster_index] = metadata
                    if(not os.path.exists(metadata_dir)):
                        os.makedirs(metadata_dir, exist_ok=True)
                    np.save(metadata_file, metadata, allow_pickle=True)
                    print(f"Cluster {cluster_index+1}/{cluster_number} done in {(time.time()-start)/60:.2f} minutes.")
                print(f"Method {method.__name__} total time: {(time.time() - starting_time_method)/60:.2f} minutes.")
            else:
                print("Loading metadata for method:", method.__name__)
                for cluster_index in range(cluster_number):
                    metadata_file = f"{metadata_dir}/cluster_{cluster_index}.npy"
                    if os.path.exists(metadata_file):
                        metadata_clusters[cluster_index] = np.load(metadata_file, allow_pickle=True).item()
                    else:
                        metadata_clusters[cluster_index] = method.generate_metadata(cluster, lowerbound=lowerbound, upperbound=upperbound)
                        np.save(metadata_file, metadata_clusters[cluster_index], allow_pickle=True)

            metadata_clusters_by_method[method.__name__] = metadata_clusters
        else:
            metadata_clusters_by_method[method.__name__] = {}

    # Step 3: Wrap and return both
    metadata_by_type = MetadataByType(
        equal=metadata_equal,
        equal_count=metadata_equal_count,
        inferior=metadata_inferior,
        inferior_count=metadata_inferior_count
    )

    return metadata_clusters_by_method, metadata_by_type


def generate_equal_metadata(data_clusterized):
    for cluster in data_clusterized :
        dimensions = cluster.columns
        dimensions = dimensions.drop("Count")
        for dimension in dimensions :
            for value in cluster[dimension].unique() :
                count_sum = cluster[dimension == value]['Count'].sum()
                print(f"Dimension: {dimension}, Value: {value}, Count Sum: {count_sum}")            



# Define the argument parser
parser = argparse.ArgumentParser(description="Run the program with a specific dataset.")
parser.add_argument(
    "dataset",
    type=str,
    help="Dataset selection: 1 for small dataset, 2 for large dataset, 3 for student dataset, 4 for diabetes dataset, 5 for adult dataset, or provide a file path."
)
parser.add_argument(
    "--queries_number",
    type=int,
    default=100,
    help="Number of queries to generate (default: 100)."
)
parser.add_argument(
    "--cluster_number",
    type=int,
    default=100,
    help="Number of queries to generate (default: 100)."
)

parser.add_argument(
    "--force_metadata",
    action="store_true",
    help="Force metadata generation even if it already exists."
)

parser.add_argument(
    "--cluster_format",
    action="store_true",
    help="Load clusters from files named 'name_1', 'name_2', ..., until no file is found instead of loading data and clusterizing it."
)

parser.add_argument(
    "--reuse_queries",
    action="store_true",
    help="Reuse previous queries instead of regenerating new ones."
)
parser.add_argument(
    "--seed",
    default=1,
    help="Seed used for random number generation (default: 1)."
)

parser.add_argument(
    "--randomize_count",
    action="store_true",
    help="Randomize the count values in the cluster files (default: False)."
)

parser.add_argument(
    "--logging",
    default="info",
    help="Set the logging level, optiosn are : info or debug (default: info)."
)

parser.add_argument(
    "--nb_dimension_queries",
    default = "all",
    help="Number of dimensions to use for queries, if all will use random number of dimensions (default: all)."
)

parser.add_argument(
    "--forced_dimensions",
    nargs='*',  # Accept multiple dimensions as a list
    default=[],
    help="Dimensions to force in queries."
)

parser.add_argument(
    "--ignored_dimensions",
    nargs='*',  # Accept multiple dimensions as a list
    default=[],
    help="Dimensions to  ignore in queries."
)

parser.add_argument(
    "--result_name",
    default="result",
    help="Name of the result file, if result is put will be named dynamically with result error and date (default: result)."
)

parser.add_argument(
    "--non_interactive",
    action="store_true",
    help="Prevents the program from asking for user input, useful for automated runs (default: False)."
)

parser.add_argument(
    "--nb_repetition",
    default=1,
    type=int,
    help="Number of repetition for each query to reduce variance (default: 1)."
)

log_file_name = "logging_output.log"
logging.basicConfig(
    level=logging.DEBUG if parser.parse_args().logging == "debug" else logging.INFO,
    format='%(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_name),
        logging.StreamHandler()
    ]
)

NON_INTERACTIVE_GLOBAL = parser.parse_args().non_interactive

args = parser.parse_args()
choice = args.dataset



if args.cluster_format:
    # Extract the base name and iterate through cluster files
    base_name = os.path.splitext(choice)[0]
    data_clusterized = []
    cluster_index = 0

    renaming_notified = 0 # To print the renaming of last column to count only once

    while True:
        cluster_file = f"{base_name}_{cluster_index}.csv"
        if os.path.exists(cluster_file):
            print("Loading cluster file:", cluster_file)
            cluster_data = pd.read_csv(cluster_file)
            data_clusterized.append(cluster_data)
            # Rename the last column to 'Count'
            if 'Count' not in cluster_data.columns:
                if(renaming_notified == 0):
                    print("Renaming las column :", cluster_data.columns[-1]," to Count.")
                    if(not NON_INTERACTIVE_GLOBAL):
                        input("Press a key to continue.")
                    renaming_notified += 1
                cluster_data.rename(columns={cluster_data.columns[-1]: 'Count'}, inplace=True)
            # Assign a count value between 0 and 10000 with smaller values more likely
            if(args.randomize_count):
                probabilities = np.exp(-np.arange(1001) / 200)  # Exponential decay for probabilities
                probabilities /= probabilities.sum()  # Normalize probabilities
                #np.random.seed(5)
                np.random.seed(cluster_index*int(args.seed))  # Set a seed based on the cluster index for reproducibility
                cluster_data['Count'] = np.random.choice(range(1001), size=len(cluster_data), p=probabilities, replace=True)
            cluster_index += 1
            logging.debug("Count values: %s", cluster_data['Count'])
        else:
            break
    


    cluster_number = len(data_clusterized)
    print(f"Number of clusters found: {cluster_number}")

    if cluster_number == 0:
        print("No clusters found. Exiting.")
        exit()

    file_path = choice
    print("Concatenating cluster to create whole data...")
    data = pd.concat(data_clusterized)
    print("Data created.")
    logging.debug("Total count: %s", data['Count'].sum())
    DATA_LEN_COUNT_METHOD_G = data['Count'].sum()/ cluster_number
    queries_file = "queries.json"
    # Check if the user wants to reuse existing queries
    queries_file = "queries.json"
    if args.reuse_queries and os.path.exists(queries_file):
        print("Loading queries from file...")
        queries = []
        with open(queries_file, "r") as f:
            for line in f:
                q = json.loads(line)
                query = {key: tuple(value) for key, value in q.items()}
                queries.append(query)
        queries = [{key: tuple(value) for key, value in q.items()}for q in queries]
        logging.debug("Queries: %s", json.dumps(queries, indent=2))
        print(f"Loaded {len(queries)} queries from file.")
    else:
        print("Generating new queries...")
        dimensions_query = data.columns
        #if "dim_0_dependant" in dimensions_query:
        #    dimensions_query = dimensions_query.drop("dim_0_dependant")
        queries = generate_queries(data, number_queries=args.queries_number,dimensions=dimensions_query, nb_dimensions_queries=args.nb_dimension_queries, forced_dimensions=args.forced_dimensions, ignored_dimensions= args.ignored_dimensions)
        with open(queries_file, "w") as f:
            for query in queries:
                serializable_query = {
                    key: [int(val[0]), int(val[1])] for key, val in query.items()
                }
                json.dump(serializable_query, f)
                f.write("\n")

else :
    #FIXME : The version that uses a database that is not allready clusterized is not up to date with the reste of the code
    # Check if the input is a number between 1 and 5
    if choice.isdigit():
        choice = int(choice)
        if choice == 1:
            file_path = "test1.csv"
            # Create a small static dataset (you can replace this with any dataset)
            data = pd.DataFrame({
                'Dimension1': [1, 2, 3, 3, 3],
                'Dimension2': [10, 20, 10, 20, 20],
                'Dimension3': [5, 4, 3, 4, 4]
            })
        elif choice == 2:
            file_path = "test2.csv"
            # Generate a larger dataset with two dimensions and around 100 values
            np.random.seed(42)
            data = pd.DataFrame({
                'Dimension1': np.random.randint(1, 11, 1000),  # Random integers between 1 and 10
                'Dimension2': np.random.choice([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 1000),  # Random choice from a set of values
                'Dimension3': np.random.randint(1, 11, 1000)
            })
        elif choice == 3:
            file_path = "databases/student.csv"
            data = pd.read_csv(file_path)
            allowed_dimensions = ["G1", "G2", "G3"]
            data = data[allowed_dimensions]
        elif choice == 4:
            file_path = "databases/diabetes_healthindicators.csv"
            data = pd.read_csv(file_path)
        elif choice == 5:
            file_path = "databases/adult.csv"
            data = pd.read_csv(file_path)
            data = data.head(1000)  # Keep only the first 1000 rows
            allowed_dimensions = ["age", "job", "academic_title", "education_level", "marital_status", "occupation", "family_position", "race", "sex", "capital_gain", "hours_per_week"]
            data = data[allowed_dimensions]
        elif choice == 10 :
            pass

        elif choice == 11 :
            pass
        else:
            print("Invalid choice. Please enter a number between 1 and 5 or provide a valid file path.")
            exit()
    else:
        # Treat the input as a file path
        file_path = choice
        if os.path.exists(file_path) and file_path.endswith(".csv"):
            data = pd.read_csv(file_path)
        else:
            print("Invalid file path. Please provide a valid path to a CSV file.")
            exit()





    # Clusterize the data
    if choice == 10:
        queries = [
            {'Dimension1': (1, 5), 'Dimension2': (6, 10)},]
        for i in range (0, 50):
            queries.append({'Dimension1': (1, 5), 'Dimension2': (6, 10)})
        cluster_2 = pd.DataFrame({'Dimension1': [1,2,3,4,5,6,7,8,9,10],'Dimension2': [6,7,8,9,10,1,2,3,4,5],'Count': [1000,1000,1000,1000,1000,1000,1000,1000,1000,1000] })
        cluster_4 = pd.DataFrame({'Dimension1': [1,2,3,4,5,6,7,8,9,10],'Dimension2': [6,7,8,9,10,1,2,3,4,5],'Count': [1,1,1,1,1,1,1,1,1,1] })

        
        data_clusterized = []
        for i in range(45):
            data_clusterized.append(cluster_2)

        for i in range(5):
            data_clusterized.append(cluster_4)
        #data_clusterized.append(cluster_2)
        #data_clusterized.append(cluster_4)

        data = pd.concat(data_clusterized)
        cluster_number = len(data_clusterized)
        file_path = "test1.csv"
    elif choice == 11 :
        queries = [
            {'Dimension1': (1, 5), 'Dimension2': (6, 10)},]
        for i in range (0, 50):
            queries.append({'Dimension1': (1, 5), 'Dimension2': (6, 10)})
        cluster_1 = pd.DataFrame({'Dimension1': [1,2,3,4,5,6,7,8,9,10],'Dimension2': [1,2,3,4,5,6,7,8,9,10],'Count': [1000,1000,1000,1000,1000,1000,1000,1000,1000,1000] })
        cluster_2 = pd.DataFrame({'Dimension1': [1,2,3,4,5,6,7,8,9,10],'Dimension2': [6,7,8,9,10,1,2,3,4,5],'Count': [1000,1000,1000,1000,1000,1000,1000,1000,1000,1000] })
        data_clusterized = []
        for i in range(45):
            data_clusterized.append(cluster_1)

        for i in range(5):
            data_clusterized.append(cluster_2)
        data = pd.concat(data_clusterized)
        cluster_number = len(data_clusterized)
        file_path = "test1.csv"

    else :
        # Generate queries
        cluster_number = args.cluster_number
        data = tensorize(data)
        data_clusterized = clusterize(data, clusters_number=cluster_number)
        queries = generate_queries(data, number_queries=args.queries_number)

#FIXME : Declared two times should be fixed
DATA_LEN_COUNT_METHOD_G = data['Count'].sum()/ cluster_number

print("Number of rows per cluster:", len(data_clusterized[0]))
if(not NON_INTERACTIVE_GLOBAL):
    input("Press Enter to continue...")

# Manage metadata for each method
methods = (
    #bruteforce_method,
    #realR_method,
    original_method,
    regression_method,
    #treshold_method,
    #count_method,
    #treshold_with_count_method,
    #regression_with_count_method
)

metadata_clusters_by_method, metadata_value = manage_metadata(
    data_clusterized,
    methods,
    cluster_number,
    file_path,
    lowerbound=0.5,
    upperbound=2,
    force_metadata=args.force_metadata,
)

process_queries_and_save_results(
    data,
    queries,
    methods,
    file_path,
    data_clusterized,
    metadata_clusters_by_method,
    metadata_value,
    cluster_number,
    repetition = args.nb_repetition,
    result_name=args.result_name
)