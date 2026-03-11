import math
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
from scipy import interpolate
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit


# @计算两曲线person相关系数
def pearson(X, Y):
    X_a = X - X.mean()
    Y_a = Y - Y.mean()
    XY_a = X_a * Y_a
    numerator = XY_a.sum()
    denominator = math.sqrt((X_a ** 2).sum()) * math.sqrt((Y_a ** 2).sum())

    if denominator == 0:
        return 'NaN'
    rhoXY = numerator / denominator
    return rhoXY


# @查找数组 array中值与 value偏差最小的元素下标
def find_closest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if abs(array[idx] - value) > 0.1:
        print("未找到接近值 " + str(value))
        return -1
    else:
        return idx


# @查找数组 array中极小值点
def find_peak(array):
    peak_id_l = []
    for i in range(3, len(array) - 3):
        if array[i] <= array[i - 1] and array[i] <= array[i + 1] \
                and array[i] <= array[i - 2] and array[i] <= array[i + 2] \
                and array[i] <= array[i - 3] and array[i] <= array[i + 3]:
            peak_id_l.append(i)

    if len(peak_id_l) == 1:
        return peak_id_l[0]
    elif len(peak_id_l) > 1:
        peak_min = array[peak_id_l[0]]
        peak_min_id = peak_id_l[0]
        for j in range(len(peak_id_l) - 1):
            if array[peak_id_l[j + 1]] < peak_min:
                peak_min = array[peak_id_l[j + 1]]
                peak_min_id = peak_id_l[j + 1]
        return peak_min_id
    else:
        return -1


# @查找数组 array中极小值点
def find_peak(array):
    peak_id_l = []
    for i in range(3, len(array) - 3):
        if array[i] <= array[i - 1] and array[i] <= array[i + 1] \
                and array[i] <= array[i - 2] and array[i] <= array[i + 2] \
                and array[i] <= array[i - 3] and array[i] <= array[i + 3]:
            peak_id_l.append(i)

    if len(peak_id_l) == 1:
        return peak_id_l[0]
    elif len(peak_id_l) > 1:
        peak_min = array[peak_id_l[0]]
        peak_min_id = peak_id_l[0]
        for j in range(len(peak_id_l) - 1):
            if array[peak_id_l[j + 1]] < peak_min:
                peak_min = array[peak_id_l[j + 1]]
                peak_min_id = peak_id_l[j + 1]
        return peak_min_id
    else:
        return -1


# @将函数 f(arr_x,arr_y)进行拉格朗日插值，新的自变量取值范围 _x
def Lagrange(arr_x, arr_y, _x):
    l = [0 for j in range(len(arr_x))]
    result = 0
    for i in range(0, len(arr_x)):
        denominator = 1
        molecular = 1
        for j in range(0, len(arr_x)):
            if i != j:
                denominator = denominator * (arr_x[i] - arr_x[j])
                molecular = molecular * (_x - arr_x[j])
        l[i] = molecular / denominator
        result = result + l[i] * arr_y[i]
    return result


# @5高斯拟合
def gaussian_fit(x, y, param0):
    def gaussian(x, *param):
        return param[0] * np.exp(-np.power(x - param[1], 2.) / (2 * np.power(param[2], 2.))) + \
            param[3] * np.exp(-np.power(x - param[4], 2.) / (2 * np.power(param[5], 2.))) + \
            param[6] * np.exp(-np.power(x - param[7], 2.) / (2 * np.power(param[8], 2.)))
        # param[9] * np.exp(-np.power(x - param[10], 2.) / (2 * np.power(param[11], 2.))) + \
        # param[12] * np.exp(-np.power(x - param[13], 2.) / (2 * np.power(param[14], 2.)))

    print(param0)
    res = param0[4] - param0[1]
    param_beg = [-np.inf, param0[1] - res, 0,
                 -np.inf, param0[4] - res, 0,
                 -np.inf, param0[7] - res, 0, ]
    param_end = [np.inf, param0[1] + res, np.inf,
                 np.inf, param0[4] + res, np.inf,
                 np.inf, param0[7] + res, np.inf, ]
    popt, pcov = curve_fit(gaussian, x, y, p=param0, bounds=(param_beg, param_end), maxfev=999999)
    print(popt)
    # print(pcov)
    plt.plot(x, y, 'b+:', label='data')
    plt.plot(x, gaussian(x, *popt), 'ro:', label='fit')
    plt.legend()
    plt.show()


# @一阶高斯拟合
def fir_gaussian_fit(x, y, param0, FWHM):
    def gaussian(x, a, b, c):
        return a * np.exp(-np.power(x - b, 2.) / (2 * np.power(c, 2.)))

    popt, pcov = curve_fit(gaussian, x, y,
                           bounds=([0.8, param0[1] - FWHM, 0], [1.2, param0[1] + FWHM, param0[2] + 1]), maxfev=99999)
    # print(popt)
    # print(pcov)
    # plt.plot(x, y, 'b+:', label='data')
    # plt.plot(x, gaussian(x, *popt), 'ro:', label='fit')
    # plt.legend()
    # plt.show()
    return popt


# @一阶超高斯拟合
def fir_supergaussian_fit(x, y, param0, FWHM):
    def super_gaussian(x, a, b, c):
        N = 3
        y0 = np.empty(len((x)))
        for i in range(len((x))):
            if (x[i] - b) < 0:
                y0[i] = a * np.exp(-np.power((-(x[i] - b) / (np.power(2, 0.5) * c)), N))
            else:
                y0[i] = a * np.exp(-np.power(((x[i] - b) / (np.power(2, 0.5) * c)), N))
        return y0

    popt, pcov = curve_fit(super_gaussian, x, y,
                           bounds=([0.8, param0[1] - FWHM, 0], [1.2, param0[1] + FWHM, param0[2] + 1]), maxfev=99999)
    # print(popt)
    # print(pcov)
    # plt.plot(x, y, 'b+:', label='data')
    # plt.plot(x, gaussian(x, *popt), 'ro:', label='fit')
    # plt.legend()
    # plt.show()
    return popt


# @质心法寻峰
def centroid_fit(x, y):
    sumOfMulti = 0
    sum_value = 0
    for (index, value) in zip(x, y):
        sumOfMulti = sumOfMulti + index * value
        sum_value = sum_value + value
    peak = sumOfMulti / sum_value
    return peak


# 三次样条函数拟合寻峰
def cubic_spline_fit(x, y):
    x_f = np.linspace(x[0], x[-1], len(x) * 100)
    f = interpolate.interp1d(x, y, kind='cubic')  # 3次样条函数插值拟合 ILS
    y_f = -f(x_f)
    peak_idx = find_peak(y_f)
    # plt.figure()
    # plt.plot(x,y,'bo')
    # plt.plot(x_f,-y_f)
    # plt.plot(x_f[peak_idx],-y_f[peak_idx],'rx')
    # plt.show()
    return [x_f, -y_f, peak_idx, x_f[peak_idx]]


# @min-max标准化
def normalize(m_array):
    arr = np.array(m_array).astype('float64')
    arr_max = np.max(arr)
    arrr_min = np.min(arr)
    for i in range(len(arr)):
        arr[i] = (arr[i] - arrr_min) / (arr_max - arrr_min)
    arr = -arr + 1
    return arr


# @给数组内元素值随机增加高斯随机噪声
def gaussian_noise(m_array, SNR):
    def gaussian_noise_kernel(noise_a, level):
        a = noise_a  # 噪声峰值
        b = 0
        sigma = 0.5
        x = np.linspace(-3 * sigma, 3 * sigma, level)
        y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * sigma)), 2.))
        return y

    arr = np.array(m_array)
    levels = 10  # 噪声水平数量
    for i in range(len(arr)):
        noise_a = arr[i] / SNR
        noise_kernel = gaussian_noise_kernel(noise_a, levels)
        noise = noise_kernel[int(levels * random.random())]
        arr[i] = arr[i] + noise  # 信号叠加噪声值
    return arr


# @给数组内元素值随机增加数值不确定度
def uncertainty(m_array, m_uncertainty):
    arr = np.array(m_array)
    # idex_list = []
    # percent = m_uncertainty  # 通道间相对辐射不确定度 0.2%
    # for i in range(len(arr)):
    #     idex = random.randint(0,len(arr)-1)     # 随机选择元素下标
    #     if idex not in idex_list:
    #         idex_list.append(idex)
    #         flag = random.randint(0,2)      # flag = 0:增大 1:保持 2:减小
    #         if flag == 0:
    #             arr[idex] = arr[idex]*(1-percent)
    #         elif flag == 1:
    #             arr[idex] = arr[idex]
    #         elif flag == 2:
    #             arr[idex] = arr[idex] * (1 + percent)

    # for i in range(len(arr)):
    #     percent = random.uniform(-m_uncertainty, m_uncertainty)
    #     arr[i] = arr[i] * (1 + percent)
    seg_len = 2
    for i in np.arange(0,len(arr), seg_len):
        percent = random.uniform(-m_uncertainty, m_uncertainty)
        arr[i:i+seg_len] = arr[i:i+seg_len] * (1 + percent)
    return arr


# 辐射计数据插值为 0.001nm间隔
def interpolate_001lar(x_value, y_value, output_filename):
    wl_beg_0 = round(x_value[1] * 1e3) / 1e3
    wl_end_0 = round(x_value[-4] * 1e3) / 1e3
    length = int(round(wl_end_0 - wl_beg_0) * 1e3)
    wl_l = np.zeros(length + 1000)
    irrad_l = np.zeros(length + 1000)
    for i in range(2, len(x_value) - 6, 5):
        wl_beg = round(x_value[i - 1] * 1e3) / 1e3
        wl_end = round(x_value[i + 4] * 1e3) / 1e3

        sample_temp_wl = x_value[i - 2: i + 6]
        sample_temp = y_value[i - 2: i + 6]
        # print(sample_temp_wl, sample_temp)
        xnew = np.arange(wl_beg, wl_end, 0.001)
        poly = interp1d(sample_temp_wl, sample_temp)
        ynew = poly(xnew)
        # print(sample_temp_wl,xnew)

        for (i, x_i) in zip(range(len(xnew)), xnew):
            idex = round((x_i - wl_beg_0) * 1000)
            wl_l[idex] = x_i
            irrad_l[idex] = ynew[i]
        np.set_printoptions(threshold=np.inf)
    sd_dataframe = {"wav": wl_l[0:idex],
                    "mean": irrad_l[0:idex]}
    sd_data = pds.DataFrame(sd_dataframe)
    sd_data.to_csv(output_filename, sep=',', float_format=None, header=True, index=False, encoding='utf-8')
