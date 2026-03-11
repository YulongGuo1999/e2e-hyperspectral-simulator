import math
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate
import RC_math


# @ 一般高斯函数
# ABO2 Band [1,0,0.016],-0.2~0.2nm
# WCO2 Band [1,0,0.048],-0.7~0.7nm
# SCO2 Band [1,0,0.064],-0.925~0.925nm
# FWHM = 2*(2*ln2)^(1/2)*c
def gaussian(x, param):
    a = param[0]
    b = param[1]
    fwhm = param[2]
    c = fwhm / (2 * pow(2 * math.log(2, math.e), 0.5))
    y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * c)), 2.))
    return y


# @ 平顶高斯函数
def flattened_gaussian(x, param):
    a = param[0]
    b = param[1]
    c = param[2]
    N = param[3]  # N=0,1,2,3...,其中 N=0时为一般高斯
    y0 = 0
    for k in range(0, N + 1):
        y0 = y0 + 1 / math.factorial(k) * np.power(((x - b) / (np.power(2, 0.5) * c)), 2 * k)
    y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * c)), 2.))
    return y * y0


# @ 超高斯函数 param = [a, x0, fwhm, N]
# FWHM = 2*np.power(ln(2), 1/n)*np.power(2, 0.5)*c
def super_gaussian(x, param, isSingle=None):
    a = param[0]
    b = param[1]
    fwhm = param[2]
    N = param[3]  # N=2,4,6...,其中 N=2时为一般高斯
    c = fwhm / (2 * pow(2, 0.5) * pow(math.log(2, math.e), 1 / N))

    # 单个自变量x，标量计算
    if isSingle:
        if (x - b) < 0:
            return a * np.exp(-np.power((-(x - b) / (np.power(2, 0.5) * c)), N))
        else:
            return a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * c)), N))

    else:
        y = [0] * len(x)
        for i in range(len(x)):
            if (x[i] - b) < 0:
                y[i] = a * np.exp(-np.power((-(x[i] - b) / (np.power(2, 0.5) * c)), N))
            else:
                y[i] = a * np.exp(-np.power(((x[i] - b) / (np.power(2, 0.5) * c)), N))
        return np.asarray(y)


# @洛伦兹函数 param = [x0, fwhm]
def lorentzian(x, param, isNor=None):
    x0 = param[0]
    fwhm = param[1]
    gamma = fwhm / 2
    lorY = gamma / (np.pi * ((x - x0) ** 2 + gamma ** 2))
    lorY_nor = 1 / (((x - x0) / gamma) ** 2 + 1)  # 归一化洛伦兹函数
    if isNor is True:
        return lorY_nor
    else:
        return lorY


# # 超高斯&&超高斯函数(不同峰值、FWHM)分段拼接仿真超高斯底部突起
def ModGauss_BottomBulge(x, param, param_mod, isSingle=None, xi=None):
    y_origin = super_gaussian(x, param)
    y_mod = super_gaussian(x, param_mod)

    x_seg = param[2] / (x[1] - x[0])
    equal_idx_right0 = np.abs(y_mod - y_origin)[int(len(x) / 2 + x_seg / 2): int(len(x) / 2 + x_seg*1.1)].argmin()
    equal_idx_right = int(len(x) / 2 + x_seg / 2) + equal_idx_right0

    # gaussian_gaussian函数分段拼接
    y_result = np.append(y_origin[:equal_idx_right], y_mod[equal_idx_right:])

    if isSingle:
        if xi < x[equal_idx_right]:
            return super_gaussian(xi, param, True)
        else:
            return super_gaussian(xi, param_mod, True)
    else:
        # print(">>ILS突起分段点{}".format(x[equal_idx_right]))
        m_BulgeIndex = proindex_cal(x, param, param_mod, 1)

        # plt.figure(figsize=(10, 5))
        # plt.suptitle("BulgeIndex: {}".format(m_BulgeIndex))
        # plt.subplot(121)
        # plt.plot(x, y_origin, 'b.-', label=f'y_origin')
        # plt.plot(x, y_mod, 'r.-', label=f'y_mod')
        # plt.legend()
        # plt.subplot(122)
        # plt.plot(x, y_origin, 'b--', linewidth=0.5, label=f'y_origin')
        # plt.plot(x, y_result, 'r-', linewidth=0.5, label=f'y_result')
        # plt.legend()
        # plt.grid(alpha=0.3)
        # plt.tight_layout()
        # plt.show()
        return y_result, m_BulgeIndex


# # 超高斯&&高斯函数相减叠加仿真超高斯顶部塌陷
def ModGauss_TopDepress(x, param, _param_mod, isSingle=None, xi=None):
    y_main = super_gaussian(x, param)  # 主峰
    y_dent = gaussian(x, _param_mod)  # 凹陷
    y_total = y_main - y_dent  # 叠加结果

    if isSingle:
        return super_gaussian(xi, param, True) - gaussian(xi, _param_mod)
    else:
        m_DepressIndex = proindex_cal(x, param, _param_mod)

        # plt.figure(figsize=(10, 5))
        # plt.suptitle("DepressIndex: {}".format(m_DepressIndex))
        # plt.subplot(121)
        # plt.plot(x, y_main, 'b.-', label=f'y_main')
        # plt.plot(x, y_dent, 'r.-', label=f'y_dent')
        # plt.legend()
        # plt.subplot(122)
        # plt.plot(x, y_main, 'b--', linewidth=0.5, label=f'y_main')
        # plt.plot(x, y_total, 'r-', linewidth=0.5, label=f'y_total')
        # plt.legend()
        # plt.grid(alpha=0.3)
        # plt.tight_layout()
        # plt.show()
        return y_total, m_DepressIndex


# 计算 ModGauss_BottomBulge函数, ModGauss_TopDepress函数线型的底部凸起/顶部凹陷指数(凸起/凹陷面积与原标准超高斯线型总面积之比)
def proindex_cal(_x, _param_origin, _param_mod, Flag=None):
    def f_g(xi, param):
        return super_gaussian(xi, param, True)

    def f_gs(xi, xl, param0, param1):
        return ModGauss_BottomBulge(xl, param0, param1, True, xi)

    def f_sg(xi, xl, param0, param1):
        return ModGauss_TopDepress(xl, param0, param1, True, xi)

    # 计算函数积分
    [v_g, error] = integrate.quad(f_g, _x[0], _x[-1], args=_param_origin)
    if Flag == 1:   # 底部突起指数
        [v_gs, error] = integrate.quad(f_gs, _x[0], _x[-1], args=(_x, _param_origin, _param_mod))
        BulgeIndex = (v_gs - v_g) / v_g
        # print(1 - BulgeIndex)
        return BulgeIndex
    else:   # 顶部塌陷指数
        [v_sg, error] = integrate.quad(f_sg, _x[0], _x[-1], args=(_x, _param_origin, _param_mod))
        DepressIndex = (v_g - v_sg) / v_g
        # print(1 - DepressIndex)
        return DepressIndex


if __name__ == '__main__':
    wl = 1600
    FWHM = 0.07
    x = np.arange(wl - 0.2, wl + 0.2, 0.002)

    # param_origin = [1, wl, FWHM, 2.4]
    # param_mod = [0.01, wl+0.003, FWHM/8, 2]
    # ModGauss_TopDepress(x, param_origin, param_mod)

    param_origin = [1, wl, FWHM, 2.5]
    param_mod = [0.05, wl, FWHM*1.5, 2.5]
    ModGauss_BottomBulge(x, param_origin, param_mod)

