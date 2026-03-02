import numpy as np
from scipy.stats import anderson
import subprocess

iterations = 10;

normal_min_stat = 10e6
normal_max_stat = -10e6
normal_acc = 0
normal_crit = []

gumbel_min_stat = 10e6
gumbel_max_stat = -10e6
gumbel_acc = 0
gumbel_crit = []

logistic_min_stat = 10e6
logistic_max_stat = -10e6
logistic_acc = 0
logistic_crit = []

exp_min_stat = 10e6
exp_max_stat = -10e6
exp_acc = 0
exp_crit = []

for i in range(0, iterations):
    subprocess.call("./ad_data_factory_test", shell=True)
    data_normal = np.loadtxt("test-anderson-normal.data", dtype=float)
    data_gumbel = np.loadtxt("test-anderson-gumbel.data", dtype=float)
    data_logistic = np.loadtxt("test-anderson-logistic.data", dtype=float)
    data_exponential = np.loadtxt("test-anderson-exponential.data", dtype=float)
    # Conduct Anderson-Darling Test 
    # Normal
    t_normal = anderson(data_normal, 'norm')
    print(t_normal.statistic)
    normal_acc += t_normal.statistic
    normal_crit = t_normal.critical_values
    normal_min_stat = min(normal_min_stat, t_normal.statistic)
    normal_max_stat = max(normal_max_stat, t_normal.statistic)

    # Gumbel
    t_gumbel = anderson(data_gumbel, 'gumbel_r')
    print(t_gumbel.statistic)
    gumbel_acc += t_gumbel.statistic
    gumbel_crit = t_gumbel.critical_values
    gumbel_min_stat = min(gumbel_min_stat, t_gumbel.statistic)
    gumbel_max_stat = max(gumbel_max_stat, t_gumbel.statistic)

    # Logistic
    t_logistic = anderson(data_logistic, 'logistic')
    print(t_logistic.statistic)
    logistic_acc += t_logistic.statistic
    logistic_crit = t_logistic.critical_values
    logistic_min_stat = min(logistic_min_stat, t_logistic.statistic)
    logistic_max_stat = max(logistic_max_stat, t_logistic.statistic)


    # Exponential
    t_exp = anderson(data_exponential, 'expon')
    print(t_exp.statistic)
    exp_acc += t_exp.statistic
    exp_crit = t_exp.critical_values
    exp_min_stat = min(exp_min_stat, t_exp.statistic)
    exp_max_stat = max(exp_max_stat, t_exp.statistic)

   
print("\nNormal")
print("Min: " + str(normal_min_stat) + " Max: " + str(normal_max_stat))
print("Average statisitc: " + str(normal_acc / iterations))
print("Critical values: " + str(normal_crit))

print("\nGumbel")
print("Min: " + str(gumbel_min_stat) + " Max: " + str(gumbel_max_stat))
print("Average statisitc: " + str(gumbel_acc / iterations))
print("Critical values: " + str(gumbel_crit))

print("\nLogistic")
print("Min: " + str(logistic_min_stat) + " Max: " + str(logistic_max_stat))
print("Average statisitc: " + str(logistic_acc / iterations))
print("Critical values: " + str(logistic_crit))

print("\nExponential")
print("Min: " + str(exp_min_stat) + " Max: " + str(exp_max_stat))
print("Average statisitc: " + str(exp_acc / iterations))
print("Critical values: " + str(exp_crit))


