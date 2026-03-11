import math

import numpy as np
from scipy.interpolate import interp1d


# 数组归一化 (min-max标准化)
def arr_normalize(_arr):
    _arr = np.asarray(_arr)
    nor_arr = np.zeros(len(_arr), dtype=float)
    i = 0
    for value in _arr:
        value_new = float(value - np.min(_arr)) / (np.max(_arr) - np.min(_arr))
        nor_arr[i] = value_new
        i += 1
    return nor_arr


# @查找数组 array中极大值点
def find_peak(array, _min, seg=3):
    peak_id = []
    peak_bool = np.zeros(len(array), dtype=bool)
    for i in range(seg, len(array) - seg):
        if all(value <= array[i] for value in array[i-seg:i]) \
                and all(value <= array[i] for value in array[i+1:i+seg])\
                and array[i]-min(array[i-seg:i+seg]) >= _min:
            peak_id.append(i)
            peak_bool[i] = True
    return peak_id, peak_bool
    # if len(peak_id_l) == 1:
    #     return peak_id_l[0]
    # elif len(peak_id_l) > 1:
    #     peak_min = array[peak_id_l[0]]
    #     peak_min_id = peak_id_l[0]
    #     for j in range(len(peak_id_l) - 1):
    #         if array[peak_id_l[j + 1]] < peak_min:
    #             peak_min = array[peak_id_l[j + 1]]
    #             peak_min_id = peak_id_l[j + 1]
    #     return peak_min_id


# 拉格朗日插值 (_inter:插值间隔, _n:插值点数)
def Lagrange_inter(_x, _y, _inter, _n=3):
    x = np.array(_x)
    y = np.array(_y)
    _inter = abs(_inter)
    if x[0] > x[-1]:
        x = x[::-1]
        y = y[::-1]

    xnew_len = math.ceil(abs(x[-1] - x[0]) / _inter)
    xnew = np.arange(x[0], x[0] + xnew_len * _inter, _inter)
    ynew = np.full(xnew_len, 999.9)
    # 拉格朗日插值
    for i in range(1, len(x), (_n - 2)):
        x_t = x[i - 1: i + (_n - 1)]
        y_t = y[i - 1: i + (_n - 1)]
        poly = interp1d(x_t, y_t)
        xnew_t = np.arange(math.ceil((x_t[0] - x[0]) / _inter) * _inter + x[0],
                           math.floor((x_t[-1] - x[0]) / _inter) * _inter + x[0],
                           _inter)
        ynew_t = poly(xnew_t)
        for (id, xt_i) in zip(range(len(xnew_t)), xnew_t):
            idx = int((xt_i - x[0]) / _inter)
            xnew[idx] = xt_i
            ynew[idx] = ynew_t[id]

    if ynew[-1] == 999.9:
        xnew = xnew[:-1]
        ynew = ynew[:-1]

    if x[0] > x[-1]:
        return xnew[::-1], ynew[::-1]
    else:
        return xnew, ynew


# @查找数组 array中值与 value偏差最小的元素下标
def find_closest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if abs(array[idx] - value) > 0.5:
        print("RC_math>>> find_closest(array, value): 未找到接近值 " + str(value))
        return -1
    else:
        return idx


# @对两一维数组(行向量) x-y进行最小二程拟合 z=(x.T@x).I@x.T@y, z=[b,k]
def LSM(x, y):
    xx = np.matrix(np.asarray([np.ones(len(x)), np.asarray(x)])).T
    yy = np.matrix([y]).T
    z = (xx.T @ xx).I @ xx.T @ yy
    return np.asarray(z).flatten()


# @计算两数组(一维)x-y的皮尔逊线性相关系数
def linecor_cal(x, y):
    return np.corrcoef(x, y)[0, 1]


# @计算两数组(一维)y&y_new的平均绝对百分比误差(MAPE), 以评估 y_new对 y的拟合程度
def MAPE_cal(_y, _y_new):
    n = len(_y)
    y = np.asarray(_y)
    y_new = np.asarray(_y_new)
    if len(y_new) != n:
        print('ERROR: RC_math.MAPE_cal(y, y_new), 输出数组y, y_new维度不一致!')
        return
    MAPE = np.sum(abs((y_new - y) / y)) / n
    return MAPE
