import pandas as pd 
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from scipy.stats import mannwhitneyu

# Let's create a reusable function for displaying pie charts
def display_pie_chart(frequencies, title, colors = ["green", "red"], autopct = '%1.1f%%', startangle = 90, 
    labels = ["subscribed", "not subscribed"]):

    plt.pie(frequencies, labels = labels, colors = colors, autopct = autopct, startangle = startangle)
    plt.title(title)

    plt.show()

# Next, let's create a reusable function for displaying bar graphs
def display_bar_graph(x_values, y_values, title, xlabel, ylabel, grid_axis = "y", figsize_x = 14, figsize_y = 6, rotation = 0):
    plt.figure(figsize = (figsize_x, figsize_y))

    plt.bar(x_values, y_values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.xticks(rotation = rotation)

    plt.grid(axis = grid_axis)

    plt.show()

# Let's now create a function for displaying a bar graph with relative 
# frequency of yes subscription status on the y axis and a numerical
# feature's groups on the x axis
def display_bar_graph_for_numerical_feature(df, independent_variable_name, groups, xlabel, title, grid_axis = "y", 
    ylabel = "Percentage of Subscriptions", figsize_x = 14, figsize_y = 6, rotation = 0):
    subscription_percentages = []

    group_labels = []

    for min, max in groups[:-1]:
        if max > min:
            group = df[(df[independent_variable_name] >= min) & (df[independent_variable_name] < max)]
            group_labels.append(f"{int(min)}-{int(max) - 1}")
        else:
            group = df[df[independent_variable_name] == min]
            group_labels.append(f"{int(min)}-{int(max)}")
        
        group_count = len(group)

        subscriptions_count = len(group[group["y"] == "yes"])

        if group_count > 0:
            subscription_percentage = (subscriptions_count / group_count) * 100
        else:
            subscription_percentage = 0
        
        subscription_percentages.append(subscription_percentage)

    min, max = groups[-1]

    group = df[(df[independent_variable_name] >= min) & (df[independent_variable_name] <= max)]
    group_count = len(group)

    subscriptions_count = len(group[group["y"] == "yes"])

    if group_count > 0:
        subscription_percentage = (subscriptions_count / group_count) * 100
    else:
        subscription_percentage = 0
        
    subscription_percentages.append(subscription_percentage)

    if max > df[independent_variable_name].max():
        max = df[independent_variable_name].max()

    group_labels.append(f"{int(min)}-{int(max)}")
    
    display_bar_graph(group_labels, subscription_percentages, title, xlabel, ylabel, grid_axis, figsize_x, figsize_y, rotation)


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
def calc_relative_frequency_between_y_value_and_custom_variable_value_combination(df, variable_name, variable_value, 
    is_subscribed_client):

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

# Afterwards, let's create a function that returns equally split ranges of a numerical variable
def get_ranges(df, numeric_independent_variable_name, step):
    min = df[numeric_independent_variable_name].min()
    max = df[numeric_independent_variable_name].max()

    ranges = []

    for i in range(min, max + 1, step):
        range_start = i
        range_end = 0

        if i >= max:
            range_end = max
        else:
            range_end = i + step

        ranges.append((range_start, range_end))
    
    return ranges

# Next, let's create a function that returns equally split ranges of a numerical variable based on percentiles
def get_ranges_through_percentiles(df, numeric_independent_variable_name, percentile_step = 10):
    ranges = []

    for i in range(0, 100, percentile_step):
        range_start = df[numeric_independent_variable_name].quantile(i / 100)

        end = i + percentile_step

        if end <= 100: 
            range_end = df[numeric_independent_variable_name].quantile((end) / 100)
        else:
            range_end = df[numeric_independent_variable_name].quantile(1)

        interval = (range_start, range_end)

        ranges.append(interval)
    
    return ranges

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

# Afterwards, let's create a function for running a Mann-Whitney U test at a significance level of 0.05 and displaying the test's results
def mann_whitney_u_test(df, independent_variable_name):
    yes_group = df[df["y"] == "yes"][independent_variable_name]
    no_group = df[df["y"] == "no"][independent_variable_name]

    stat, p_value = mannwhitneyu(yes_group, no_group)

    print("p-value:", format_p_value(p_value))