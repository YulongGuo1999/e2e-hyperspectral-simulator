import numpy as np
import pandas as pds
from scipy import interpolate
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.pyplot import figure
import math


# @ 一般高斯函数
# ABO2 Band [1,0,0.016],-0.2~0.2nm
# WCO2 Band [1,0,0.048],-0.7~0.7nm
# SCO2 Band [1,0,0.064],-0.925~0.925nm
# FWHM = 2*(2*ln2)^(1/2)*c
def gaussian(x, param):
    a = param[0]
    b = param[1]
    c = param[2]
    y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * c)), 2.))
    return y


# @ 超高斯函数
def super_gaussian(x, param):
    a = param[0]
    b = param[1]
    c = param[2]
    N = param[3]    # N=2,4,6...,其中 N=2时为一般高斯
    y = [0]*len(x)
    for i in range(len((x))):
        if (x[i]-b) < 0:
            y[i] = a * np.exp(-np.power((-(x[i] - b) / (np.power(2, 0.5) * c)), N))
        else:
            y[i] = a * np.exp(-np.power(((x[i] - b) / (np.power(2, 0.5) * c)), N))
    return np.asarray(y)


# @ 平顶高斯函数
def flattened_gaussian(x, param):
    a = param[0]
    b = param[1]
    c = param[2]
    N = param[3]    # N=0,1,2,3...,其中 N=0时为一般高斯
    y0 = 0
    for k in range(0, N + 1):
        y0 = y0 + 1 / math.factorial(k) * np.power(((x - b) / (np.power(2, 0.5) * c)), 2*k)
    y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * c)), 2.))
    return y * y0
