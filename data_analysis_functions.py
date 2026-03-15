import pandas as pd 
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency

# Let's create a reusable function for displaying pie charts
def display_pie_chart(frequencies, title, colors = ["green", "red"], autopct = '%1.1f%%', startangle = 90, 
    labels = ["subscribed", "not subscribed"]):

    plt.pie(frequencies, labels = labels, colors = colors, autopct = autopct, startangle = startangle)
    plt.title(title)

    plt.show()

# Next, let's create a reusable function for displaying bar graphs
def display_bar_graph(x_values, y_values, title, xlabel, ylabel, grid_axis = "y", figsize_x = 14, figsize_y = 6):
    plt.figure(figsize = (figsize_x, figsize_y))

    plt.bar(x_values, y_values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.grid(axis = grid_axis)

    plt.show()

# After that, let's create a reusable function for calculating a single frequency of a y variable value and another feature's 
# value combination
def calc_frequency_between_y_value_and_custom_variable_value_combination(df, variable_name, variable_value, is_subscribed_client):
    if(is_subscribed_client == True):
        frequency = len(df[(df[variable_name] == variable_value) & (df["y"] == "yes")])
    else: 
        frequency = len(df[(df[variable_name] == variable_value) & (df["y"] == "no")])
    
    return frequency

# Similarly, let's create a reusable function for calculating a single relative frequency of a y variable value and another 
# feature's value combination
def calc_relative_frequency_between_y_value_and_custom_variable_value_combination(df, variable_name, variable_value, is_subscribed_client):
    if(is_subscribed_client == True):
        frequency = len(df[(df[variable_name] == variable_value) & (df["y"] == "yes")])
    else: 
        frequency = len(df[(df[variable_name] == variable_value) & (df["y"] == "no")])
    
    relative_frequency = (frequency / len(df[(df[variable_name] == variable_value)])) * 100

    return round(relative_frequency, 2)

# Let's also create a reusable function for calculating frequencies of subscription status and independent categorical variable combinations
def calc_frequencies_between_y_and_custom_variable_combinations(df, variable_name, variable_values):
    categories_frequencies = list()
    
    for variable_value in variable_values:

        yes_frequency = calc_frequency_between_y_value_and_custom_variable_value_combination(df, variable_name, variable_value, True)
        categories_frequencies.append(yes_frequency)

        no_frequency = calc_frequency_between_y_value_and_custom_variable_value_combination(df, variable_name, variable_value, False)
        categories_frequencies.append(no_frequency)
    
    return categories_frequencies

# Next, let's create a reusable function for calculating subscription status frequencies for a specific category value 
# of a categorical independent variable
def calculate_frequencies_for_y_and_column_value(df, independent_variable_name, independent_variable_value):
    yes_frequency = calc_frequency_between_y_value_and_custom_variable_value_combination(df, independent_variable_name, 
        independent_variable_value, True)
    no_frequency = calc_frequency_between_y_value_and_custom_variable_value_combination(df, independent_variable_name, 
        independent_variable_value, False)
    
    frequencies = [yes_frequency, no_frequency]

    return frequencies

# After that, let's create a function for formatting p-values so that they are printed in a more readable way.
def format_p_value(p_value):
    if p_value < 0.001:
        return "p-value < 0.001"
    else:
        return f"p-value = {p_value:.4f}"
    
# Next, let's create a function for running a chi-square test at a significance level of 0.05 and displaying the test's results
def chi_square_test(df, independent_variable_name, dependent_variable_name = "y"):
    contigency_table = pd.crosstab(df[independent_variable_name], df[dependent_variable_name])
    chi2, p_value, dof, expected = chi2_contingency(contigency_table)

    print("p-value:", format_p_value(p_value))