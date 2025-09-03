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
warnings.filterwarnings("error")
from sortedcontainers import SortedDict
from utility_functions import get_value_within_bounds_from_metadata
from utility_functions import generate_equal_count_metadata, generate_inferior_count_metadata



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
    

    #if(abs(round(predicted_value)-predicted_value) < 0.01): #Rounding of value if it is very close to an integer, to match what is probably present in the database
    #    predicted_value = round(predicted_value)

    '''
    if(predicted_value>2):
        if(abs(predicted_value-upperbound) < abs(predicted_value-lowerbound)): #Plus proch du upperbound
            predicted_value = math.trunc(predicted_value)
        else:
            predicted_value = math.ceil(predicted_value)
    '''

    #FIXME : This is to prevent high variation of resulting R when the value evaluated is close to the bounds, the behavior for big values is hard to evaluate and it create some error of overestimation for some cases, a better solution probably exist
    upperbound= upperbound + upperbound * 0.1
    lowerbound= lowerbound - lowerbound * 0.1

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
        logging.warning(f"n : {n}")    
        logging.warning(f"sum_squared_diff : {sum_squared_diff}") 
        logging.warning("Error found: %s", str(e))


    # Compute z-scores
    z_upper = (upperbound - predicted_value) / se_pred
    z_lower = (lowerbound - predicted_value) / se_pred

    logging.debug(f"Standard error (se_pred): {se_pred}")
    logging.debug(f"Z-scores: z_upper={z_upper}, z_lower={z_lower}")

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
        '''
        if np.all(data[dim1] == data[dim1].iloc[0]) or np.all(data[dim2] == data[dim2].iloc[0]):
            logging.warning(f"[Forced Fit] Data for dimensions {dim1} and {dim2} is constant. Attempting forced regression fit.")
            # Attempt manual regression if shape is still valid
            try:
                model = LinearRegression()
                #FIXME : Le count est il correct 
                model.fit(data[dim1].values.reshape(-1, 1), data[dim2].values, sample_weight=data['Count'].values)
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
                logging.error(f"Failed to fit model for {dim1} and {dim2}: {e}")
            continue
        '''

        #pearson_result = pearsonr(data[dim1], data[dim2])[0]
        #FIXME : Might yield result that are close to 0 but regression could still have little error, a mean absolute error would probably be more fitting
        pearson_result = weighted_pearsonr(data[dim1], data[dim2], data['Count'].values)
        logging.debug(f"Pearson correlation for {dim1} and {dim2}: {pearson_result}")
        if(pearson_result <= lowerbound or pearson_result >= upperbound):
            model = LinearRegression()
            model = model.fit(data[[dim1]].values, data[dim2].values, sample_weight=data['Count'].values)
            '''            predictions = model.predict(data[[dim1]].values)

            residuals = data[dim2] - predictions

            sigma_hat = np.sqrt(np.sum(residuals ** 2) / (n - 2)) 

            d_mean = np.mean(data[dim1]) 

            d_values = data[dim1].values

            sum_squared_diff = np.sum((d_values - d_mean) ** 2)
            '''



            predictions = model.predict(data[[dim1]].values)

            residuals = data[dim2] - predictions

            sigma_hat = np.sqrt(np.sum((residuals ** 2) * data['Count'].values) / (np.sum(data['Count'].values) - 2))

            d_mean = np.average(data[dim1], weights=data['Count'].values)

            d_values = data[dim1].values

            sum_squared_diff = np.sum(data['Count'].values * (d_values - d_mean) ** 2)

            #se_pred = sigma_hat * np.sqrt(1/n + ((d0 - d_mean) ** 2) / sum_squared_diff)

            metadata [(dim1, dim2)] = {
                'model': model,
                'sigma_hat': sigma_hat,
                'd_mean': d_mean,
                'sum_squared_diff': sum_squared_diff
            }

            logging.debug(f"Model found for {dim1} and {dim2}: {model.coef_[0]} * x + {model.intercept_}")
        #input("Press a key to continue...")
    return metadata


#FIXME : Might need a better method
def weighted_pearsonr(x, y, weights):
    """
    Compute the weighted Pearson correlation between x and y using weights.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    weights = np.asarray(weights)

    # Weighted means
    mean_x = np.average(x, weights=weights)
    mean_y = np.average(y, weights=weights)

    # Weighted covariance
    cov_xy = np.average((x - mean_x) * (y - mean_y), weights=weights)

    # Weighted variances
    var_x = np.average((x - mean_x)**2, weights=weights)
    var_y = np.average((y - mean_y)**2, weights=weights)

    # Pearson correlation
    return cov_xy / np.sqrt(var_x * var_y)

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

    # Compute z-scores
    z_upper = (upperbound - predicted_values) / se_pred
    z_lower = (lowerbound - predicted_values) / se_pred

    # Compute probabilities from normal distribution
    probabilities = norm.cdf(z_upper) - norm.cdf(z_lower)
    return probabilities


def approximate_R_for_query(data, metadata_equal, metadata_inferior, query, metadata, wholeDataSize=0):
    dimensions = query.keys()
    estimated_dimension = set()
    final_product_terms = []
    data_len = len(data) #FIXME : Should-it be sum of counts ?
    estimated_dimension = set()
    #debugEnabled = logging.getLogger().isEnabledFor(logging.DEBUG)
    unique_values_cache = {}

    for dim1, dim2 in itertools.combinations(dimensions, 2): # for each pair of dimensions
        if (dim1, dim2) in metadata: # check if metadata exists for the pair
                current_metadata = metadata[(dim1, dim2)] # get the metadata for the pair
                if dim1 not in unique_values_cache:
                    unique_values_cache[dim1] = np.array(data[dim1].unique())
                dim1_values = unique_values_cache[dim1]
                valid_mask = (dim1_values >= query[dim1][0]) & (dim1_values <= query[dim1][1])
                valid_values = dim1_values[valid_mask]    
                estimated_values = []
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
                estimated_dimension.update([dim1, dim2])
                #within_threshold = data[(data[dim1] == value)]
                count_values = np.array([metadata_equal[dim1][v] for v in valid_values])
                estimated_values = ((estimated_values * count_values) / wholeDataSize)
                sum_estimated_values = np.sum(estimated_values)
                if(sum_estimated_values == 0):
                    return 0
                final_product_terms.append(sum_estimated_values)
    for dimension in dimensions: 
        if dimension not in estimated_dimension:
            #within_threshold = data.loc[(data[dimension] >= query[dimension][0]) & (data[dimension] <= query[dimension][1])]
            #sum_within_threshold = within_threshold['Count'].sum() 
            sum_within_threshold = get_value_within_bounds_from_metadata(metadata_inferior, dimension, query[dimension][0], query[dimension][1])
            R =  sum_within_threshold / wholeDataSize
            final_product_terms.append(R)
    logging.debug(f"Query: {query}")
    logging.debug(f"Final product terms: {final_product_terms}")
    #input("Press a key to continue...")
    return np.prod(final_product_terms) 
            
    metadata = {}
    for cluster in data_clusterized:
        dimensions = cluster.columns
        dimensions = dimensions.drop("Count")
        for dimension in dimensions:
            values = sorted(cluster[dimension].unique())
            for value in values:
                count_row = len(cluster[cluster[dimension] == value])
                metadata[(dimension, value)] = count_row
                with open("metadata_test.csv", "a") as f:
                    f.write(f"{dimension},{value},{count_row}\n")
    return metadata

def is_count():
    return True


name = "regression_with_count_method"

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    # Create a small static database as a pandas DataFrame
    data = pd.DataFrame({
            'A': [1,2,3,4,5],
            'B': [5, 11, 14, 20, 27],
            'Count': [100, 1, 1, 1, 1]
        })

    # Define a query with lower and upper thresholds for each dimension
    query = {
        'A': (1, 2), 
        'B': (0,12)
    }
    #print(list(query.keys())[0])
    metadata = generate_metadata(data)
    metadata_equal = generate_equal_count_metadata(data)
    metadata_inferior = generate_inferior_count_metadata(data)
    result = approximate_R_for_query(data, metadata_equal, metadata_inferior, query, metadata, data['Count'].sum())