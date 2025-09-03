import pandas as pd
import itertools
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
import bisect as bisect
from scipy.stats import norm
import math
import warnings
import logging
from utility_functions import get_value_within_bounds_from_metadata
from sortedcontainers import SortedDict
from utility_functions import generate_equal_metadata
from utility_functions import generate_inferior_metadata

warnings.filterwarnings("error")


def compute_value_probability(d_value, model, sigma_hat, n, d_mean, sum_squared_diff, upperbound, lowerbound):
    """
    Computes P(lowerbound ≤ d' ≤ upperbound | d = d_value) using a linear regression model.

    Parameters:
    - d_value (float): Input value d₀ at which prediction is made
    - model (LinearRegression): Trained scikit-learn LinearRegression model
    - sigma_hat (float): Estimated standard deviation of residuals (σ̂)
    - n (int): Number of observations
    - d_mean (float): Mean of the independent variable (𝑑̄)
    - sum_squared_diff (float): Sum of squared deviations Σ(dᵢ − 𝑑̄)²
    - upperbound (float): Upper bound of interval (u)
    - lowerbound (float): Lower bound of interval (l)

    Returns:
    - float: Probability that the predicted value lies within [lowerbound, upperbound]
    """
    # Predict value at d₀ using the model
    predicted_value = model.predict(np.array([[d_value]]))[0]

    #if(abs(round(predicted_value)-predicted_value) < 0.001): #Rounding of value if it is very close to an integer, to match what is probably present in the database
    #    predicted_value = round(predicted_value)

    #FIXME : This is to prevent high variation of resulting R when the value evaluated is close to the bounds, the behavior for big values is hard to evaluate and it create some error of overestimation for some cases, a better solution probably exist
    upperbound = upperbound + upperbound * 0.1
    lowerbound = lowerbound - lowerbound * 0.1

    if(sigma_hat == 0):
        if (lowerbound*0.99) <= predicted_value <= (upperbound*1.01):
            return 1.0
        else:
            return 0.0

    # Compute standard error at d₀
    try :
        if(sum_squared_diff!=0):
            se_pred = (sigma_hat ) * np.sqrt(1/n + ((d_value - d_mean) ** 2) / sum_squared_diff)
        else :
            logging.warning("Edgecase sum square diff is equal to 0")
            se_pred = 1
    except Exception as e:
        logging.warning("n : ", n)    
        logging.warning("sum_squared_diff : ", sum_squared_diff) 
        logging.warning("Error found press a key to continue.")



    # Compute z-scores
    z_upper = (upperbound - predicted_value) / se_pred
    z_lower = (lowerbound - predicted_value) / se_pred

    # Compute probability using standard normal CDF
    probability = norm.cdf(z_upper) - norm.cdf(z_lower)

    return probability


def has_metadata():
    return True


def generate_metadata(data,lowerbound=-0.9, upperbound=0.9):
    dimensions = data.columns
    dimensions = list(dimensions)
    dimensions.remove('Count')
    metadata = dict()
    n = len(data)
    for dim1, dim2 in itertools.combinations(dimensions, 2):
        if np.all(data[dim1] == data[dim1].iloc[0]) or np.all(data[dim2] == data[dim2].iloc[0]):
            # Attempt manual regression if shape is still valid
            try:
                model = LinearRegression()
                model.fit(data[dim1].values.reshape(-1, 1), data[dim2].values)
                predictions = model.predict(data[dim1].values.reshape(-1, 1))
                residuals = data[dim2] - predictions

                sigma_hat = np.sqrt(np.sum(residuals ** 2) / (n - 2)) if n > 2 else 0
                d_mean = np.mean(data[dim1])
                sum_squared_diff = np.sum((data[dim1] - d_mean) ** 2)

                metadata[(dim1, dim2)] = {
                    'model': model,
                    'sigma_hat': sigma_hat,
                    'd_mean': d_mean,
                    'sum_squared_diff': sum_squared_diff
                }

                logging.warning(f"[Forced Fit] Linear model stored for {dim1} and {dim2}: d2 ≈ d1 * {model.coef_[0]} + {model.intercept_}")
            except Exception as e:
                logging.warning(f"Failed to fit model for {dim1} and {dim2}: {e}")
            continue

        pearson_result = pearsonr(data[dim1], data[dim2])[0]

        if(pearson_result <= lowerbound or pearson_result >= upperbound):
            model = LinearRegression()
            model = model.fit(data[[dim1]].values, data[dim2].values)

            predictions = model.predict(data[[dim1]].values)

            residuals = data[dim2] - predictions

            sigma_hat = np.sqrt(np.sum(residuals ** 2) / (n - 2)) 

            d_mean = np.mean(data[dim1]) 

            d_values = data[dim1].values

            sum_squared_diff = np.sum((d_values - d_mean) ** 2)

            #se_pred = sigma_hat * np.sqrt(1/n + ((d0 - d_mean) ** 2) / sum_squared_diff)

            metadata [(dim1, dim2)] = {
                'model': model,
                'sigma_hat': sigma_hat,
                'd_mean': d_mean,
                'sum_squared_diff': sum_squared_diff
            }

            print("Model found for ", dim1, " and ", dim2, " : ", model.coef_[0], " * x + ", model.intercept_)
        #input("Press a key to continue...")
    return metadata

def compute_value_probability_vectorized(
    d_values, model, sigma_hat, n, d_mean, sum_squared_diff, upperbound, lowerbound
):
    """
    Vectorized version of compute_value_probability.

    Parameters:
    - d_values (array-like): List or NumPy array of input values d₀
    - model (LinearRegression): Trained scikit-learn LinearRegression model
    - sigma_hat (float): Estimated standard deviation of residuals (σ̂)
    - n (int): Number of observations
    - d_mean (float): Mean of the independent variable (𝑑̄)
    - sum_squared_diff (float): Sum of squared deviations Σ(dᵢ - 𝑑̄)²
    - upperbound (float): Upper bound of interval (u)
    - lowerbound (float): Lower bound of interval (l)

    Returns:
    - np.ndarray: Array of probabilities for each d_value
    """
    d_values = np.asarray(d_values).reshape(-1, 1)

    # Slightly relax the bounds
    upperbound *= 1.1
    lowerbound *= 0.9

    # Predict values for all d_values
    predicted_values = model.predict(d_values)

    if sigma_hat == 0 or sum_squared_diff == 0:
        # Handle edge case where regression is perfect or nearly constant
        inside_bounds = (predicted_values >= lowerbound * 0.99) & (predicted_values <= upperbound * 1.01)
        return np.where(inside_bounds, 1.0, 0.0)

    # Compute standard errors for each value
    deltas = d_values.flatten() - d_mean  
    se_pred = sigma_hat * np.sqrt(1/n + (deltas ** 2) / sum_squared_diff)
    #!!!JUST FOR TESTING PURPOSES!!!
    #se_pred = sigma_hat 
    print("A")

    # Compute z-scores
    z_upper = (upperbound - predicted_values) / se_pred
    z_lower = (lowerbound - predicted_values) / se_pred

    # Compute probabilities from normal distribution
    probabilities = norm.cdf(z_upper) - norm.cdf(z_lower)
    return probabilities


def approximate_R_for_query(data, metadata_equal, metadata_inferior, query, metadata, wholeDataSize=0):
    data_len = len(data)
    dimensions = list(query.keys())
    final_product_terms = []
    estimated_dimension = set()
    debugEnabled = logging.getLogger().isEnabledFor(logging.DEBUG)
    unique_values_cache = {}
    for dim1, dim2 in itertools.combinations(dimensions, 2): # for each pair of dimensions
        #FIXME : If dim and dim2 are inverted the test is not true, happens when using argument of main to force certain dimensions
        if (dim1, dim2) in metadata: # check if metadata exists for the pair
                current_metadata = metadata[(dim1, dim2)] # get the metadata for the pair
                #FIXME : Might be a faster way to get those values using metadata
                #valid_values = [val for val in data[dim1].unique() if query[dim1][0] <= val <= query[dim1][1]]# get the valid values for the first dimension
                if dim1 not in unique_values_cache:
                    unique_values_cache[dim1] = np.array(data[dim1].unique())
                dim1_values = unique_values_cache[dim1]
                valid_mask = (dim1_values >= query[dim1][0]) & (dim1_values <= query[dim1][1])
                valid_values = dim1_values[valid_mask]
                estimated_values = []
                '''
                for value in valid_values:
                    value_probability = compute_value_probability(
                        value,
                        current_metadata['model'],
                        current_metadata['sigma_hat'],
                        len(data),
                        current_metadata['d_mean'],
                        current_metadata['sum_squared_diff'],
                        query[dim2][1],
                        query[dim2][0]
                    )
                    if(not(math.isnan(value_probability))):
                        estimated_dimension.append(dim1)
                        estimated_dimension.append(dim2)
                        #estimated_values.append((value_probability * len(data[(data[dim1] == value)])) / (len(data)))
                        estimated_values.append((value_probability * metadata_equal[dim1][value]) / (len(data)))
                '''
                estimated_values = compute_value_probability_vectorized(
                    valid_values,
                    current_metadata['model'],
                    current_metadata['sigma_hat'],
                    data_len,
                    current_metadata['d_mean'],
                    current_metadata['sum_squared_diff'],
                    query[dim2][1],
                    query[dim2][0]
                )
                estimated_dimension.update([dim1, dim2]) # Add both dimensions to the estimated dimension set
                weights = np.array([metadata_equal[dim1][v] for v in valid_values])
                estimated_values = (estimated_values * weights) / data_len # Normalize by the total number of rows in the data
                sum_estimated_values = np.sum(estimated_values)
                if debugEnabled:
                    logging.debug(f"Estimated value for {dim1} and {dim2}: {sum_estimated_values}")
                if sum_estimated_values == 0:
                    return 0
                final_product_terms.append(sum_estimated_values)


    #Traitement des dimensions pour lesquelles une regression n'est pas stocké, avec la méthode original
    for dimension in dimensions: 
        if dimension not in estimated_dimension:
            #R = len(data[(data[dimension] >= query[dimension][0]) & (data[dimension] <= query[dimension][1])]) / len(data)
            #print( "R =", metadata_inferior.get((dimension, query[dimension][1])), " - ", metadata_inferior.get((dimension, query[dimension][0]-1),0), "/", len(data))
            R = get_value_within_bounds_from_metadata(metadata_inferior, dimension, query[dimension][0], query[dimension][1]) / data_len
            if(R==0):
                return 0
            final_product_terms.append(R)
            #print("final_product_terms ", final_product_terms)
    logging.debug(f"Query: {query}")
    logging.debug(f"Final product terms: {final_product_terms}")
    #input("Press a key to continue...")
    return np.prod(final_product_terms) 


def is_count():
    return False

                

name = "regression_method"
if __name__ == "__main__":
    # Create a small static database as a pandas DataFrame
    data = pd.DataFrame({
            'A': [10]*900 + [20]*100,
            'D': [20]*900 + [40]*50 + [39]*25 + [41]*25,
            'Count': [1]*1000
        })
    query = {'A': (10,20), 'D': (20,40)}

    min_r = float('inf')
    best_pair = None
    for i in range(0,1001,100):
        for j in range(0,1001, 100):
            # Create a copy of the data and add the new pair
            temp_data = data.copy()
            temp_data = pd.concat([temp_data, pd.DataFrame([{'A': i, 'D': j, 'Count': 1}])], ignore_index=True)

            # Compute the Pearson correlation
            pearson_corr = pearsonr(temp_data['A'], temp_data['D'])[0]
            temp_metadata = generate_metadata(temp_data)
            temp_metadata_inferior = generate_inferior_metadata(temp_data)
            temp_metadata_equal = generate_equal_metadata(temp_data)
            temp_result = approximate_R_for_query(temp_data, temp_metadata_equal, temp_metadata_inferior, query, temp_metadata)

            # Check if the Pearson correlation exceeds 0.9
            if pearson_corr > 0.9:
                # Generate metadata and compute R
                temp_result = approximate_R_for_query(temp_data, temp_metadata_equal, temp_metadata_inferior, query, temp_metadata)
                print("Pearson score", pearson_corr)
                print((i,j),"R : ",temp_result)
                # Update the minimum R and best pair if necessary
                if temp_result < min_r:
                    #best_model = temp_metadata[(list(temp_metadata.keys())[0])]
                    min_r = temp_result
                    best_pair = (i, j)
            else :
                print("Pearson under threshold", pearson_corr)
                print((i,j),"R : ",temp_result)
                temp_result = approximate_R_for_query(temp_data, temp_metadata_equal, temp_metadata_inferior, query, temp_metadata)


    print("Pearson score", pearson_corr)
    #coef = best_model['model'].coef_[0]
    #intercept = best_model['model'].intercept_
    print(f"Smallest R: {min_r} found with pair: {best_pair}")

    # Define a query with lower and upper thresholds for each dimension
    print("Pearson :", pearsonr(data['A'], data['D'])[0])
    # Call the function with the query
    #print(list(query.keys())[0])
    metadata = generate_metadata(data)

    metadata_inferior = generate_inferior_metadata(data)
    metadata_equal = generate_equal_metadata(data)
    #input("Press key to continue...")
    result = approximate_R_for_query(data,  metadata_equal, metadata_inferior, query, metadata)
    print("R for query", result)