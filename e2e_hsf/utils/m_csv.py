import numpy as np
import pandas as pds
from scipy.signal import find_peaks, peak_widths


def sd_rad_unpack(filename, wl_beg, wl_end):
    df = pds.read_table(filename, sep=',', skiprows=1, header=None, encoding='utf-8', usecols=[1, 2]).values
    wl = np.array(df[:,0])[wl_beg-350:wl_end-350]
    energy = np.array(df[:,1])[wl_beg-350:wl_end-350]   # W*m-2*nm-1*sr-1
    return [wl, energy]


def dn_unpack(filename):
    # df = pds.read_table(filename, sep=',', skiprows=1, header=None, encoding='utf-8', index_col=0).values
    df = pds.read_table(filename, sep=',', skiprows=0, header=None, encoding='utf-8', index_col=None).values
    return np.array(df)


def dnt_unpack(filename):
    df = pds.read_table(filename, sep=',', skiprows=1, header=None, encoding='utf-8', index_col=0).values
    return np.array(df)


def wl_unpack(filename):
    df = pds.read_table(filename, sep=',', skiprows=1, header=None, encoding='utf-8', index_col=0).values
    return np.array(df)


def baseline(wl, energy, wl_beg, wl_end):
    # 基线校正（使用简单的最小二乘多项式拟合）
    # 寻找峰值
    peaks, _ = find_peaks(-energy, prominence=0.0005)
    # 峰值的宽度
    widths = peak_widths(-energy, peaks, rel_height=0.005)

    # 为基线拟合使用峰值外的数据
    mask = np.ones_like(energy, dtype=bool)
    # for peak, width in zip(peaks, widths[0]):
    #     mask[int(peak - width):int(peak + width)] = False

    # for i in np.arange(373, 1057, 1):
    for i in np.arange(5, 14, 1):
        mask[i] = False
    # 多项式拟合基线
    baseline_values = np.polyfit(wl[mask], energy[mask], 3)
    baseline_poly = np.poly1d(baseline_values)
    # 计算基线并进行校正
    baseline = baseline_poly(np.arange(wl_beg, wl_end+0.001, 0.001))
    # plt.figure()
    # plt.plot(np.arange(wl_beg, wl_end+0.001, 0.001), baseline)
    # plt.plot(wl, energy,'.')
    # plt.show()
    return baseline



