import numpy as np
import pandas as pds
from scipy import interpolate
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.pyplot import figure
import os
import SCIATRAN as scia
import math
import m_ils
import m_math
import m_solar
import sc_define as Def

PLOT = 0
IS_Single = 0
OUT_file = 1
m_band = 1  # 0:ABO2 1:WCO2 2:SCO2



# @获取高分辨率太阳光谱、夫郎禾费吸收线位置
def get_solar_data(band):
    # 三个波段太阳夫郎禾费吸收线位置
    # Frhf_o2 = [758.812, 761.909, 764.238, 765.972, 767.178, 768.239, 770.110, 772.975, 774.486, 777.41]
    Frhf_o2 = [758.812, 761.909, 764.238, 765.972, 767.178, 768.239, 770.110]
    # Frhf_wco2 = [1596.44576, 1598.5128, 1600.21198, 1606.44183, 1612.03891, 1613.03379, 1619.02472]
    Frhf_wco2 = [1596.446, 1598.513, 1600.212, 1606.442, 1612.039, 1613.034, 1619.025]  # 2,5
    # Frhf_sco2 = [2044.99884, 2054.42965, 2056.96095, 2058.98328, 2060.84445, 2063.53385, 2070.42751, 2074.2549]
    Frhf_sco2 = [2045.0, 2054.431, 2056.96, 2058.983, 2063.533, 2070.422, 2074.254]

    if band == 0:
        solar_irrad_filename = r'./solar/Kurucz/750-780nm_001res.csv'  # O2波段高分辨率太阳光谱数据
        m_Frhf = Frhf_o2
    elif band == 1:
        solar_irrad_filename = r'./solar/Kurucz/1590-1630nm_001res.csv'
        m_Frhf = Frhf_wco2
    elif band == 2:
        solar_irrad_filename = r'./solar/Kurucz/2035-2085nm_001res.csv'
        m_Frhf = Frhf_sco2
    [m_solar_wl, m_solar_irrad] = m_solar.open_solar_irrad(solar_irrad_filename)
    solar_data_dict = {"solar_wl": m_solar_wl, "solar_irrad": m_solar_irrad, "Frhf": m_Frhf}
    return solar_data_dict


# @定义采样中心波长(起始波长，光谱分辨率，光谱采样率，谱段宽度)
def simu_sample_wl(wl_beg, res, N_sr, wl_len):
    delta_l = res / N_sr  # 光谱采样间隔
    width = int(wl_len / delta_l)  # 光谱维像元数宽度
    # res/N_sr 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex = np.arange(0, width, 1)
    wl_measure = np.empty(width)
    for j in range(width):
        wl_measure[j] = wl_beg + delta_l * j
    # res/N_sr/10 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex_01res = np.arange(0, width, 0.1)
    wl_measure_01res = np.empty(width * 10)
    for j in range(width * 10):
        wl_measure_01res[j] = wl_beg + delta_l * (j / 10)
    return [wl_idex, wl_measure, wl_idex_01res, wl_measure_01res]


# @由初始色散系数定义采样中心波长(起始波长，光谱分辨率，光谱采样率，谱段宽度)
def coeff_sample_wl(wl_beg, res, N_sr, wl_len, band):
    delta_l = res / N_sr  # 光谱采样间隔
    # coeff = [[1.92370303e-02, -1.51595607e-06, -5.43699005e-10, 9.79626465e-14, -5.86273461e-18],
    #          [6.37099478e-02, -7.06558621e-06, -9.31922416e-11, -3.77893239e-12, 2.91425918e-15],
    #          [8.47501550e-02, -8.08853505e-06, -1.37538033e-09, -5.21004216e-12, 5.88344701e-15]]
    coeff = [[delta_l, -1.51595607e-06, -5.43699005e-10, 9.79626465e-14, -5.86273461e-18],
             [delta_l, -7.06558621e-06, -9.31922416e-11, -3.77893239e-12, 2.91425918e-15],
             [delta_l, -8.08853505e-06, -1.37538033e-09, -5.21004216e-12, 5.88344701e-15]]
    coeff_band = coeff[band]
    width = int(wl_len / delta_l)  # 光谱维像元数宽度
    # res/N_sr 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex = np.arange(0, width, 1)
    wl_measure = np.empty(width)
    for j in range(width):
        wl_temp = wl_beg
        for k in range(1):
            wl_temp += coeff_band[k] * pow(j, k + 1)
        wl_measure[j] = wl_temp
    # res/N_sr/10 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex_01res = np.arange(0, width, 0.1)
    wl_measure_01res = np.empty(width * 10)
    for j in range(width * 10):
        wl_temp = wl_beg
        for k in range(2):
            wl_temp += coeff_band[k] * pow(j / 10, k + 1)
        wl_measure_01res[j] = wl_temp
    return [wl_idex, wl_measure, wl_idex_01res, wl_measure_01res]


def m_plot(m_frhf, m_wl_seg, m_rad_conv_seg, m_popt):
    plt.plot(m_wl_seg, m_rad_conv_seg, '.b')
    x_t = np.arange(m_wl_seg[0], m_wl_seg[-1], 0.001)
    plt.plot(x_t, m_ils.gaussian(x_t, m_popt), 'green', label='fit', linewidth=1)
    plt.plot(m_popt[1], m_popt[0], 'r+')
    plt.axvline(m_frhf, color='y', linewidth=1)
    box = {
        'facecolor': 'white',
        'edgecolor': 'black',
        'boxstyle': 'round'
    }
    plt.text(m_wl_seg[0], 0.92,'Frhf_peak: {:.4f}\nFit_peak:   {:.4f}\n  Offset:    {:.4f}'
             .format(m_frhf, m_popt[1], abs(m_popt[1] - m_frhf)),fontsize=10,
             color="b", style="italic", verticalalignment='center', bbox=box, ha="left", va="top")


def offset_cal(frhf_i, wl_beg_i, FWHM_i, N_sr_i, seg_w_i, del_wl_i, res_i, seg_w_t, SNR_i, ils_N_i, uncertainty_i):
    seg_n = seg_w_t / FWHM_i * N_sr_i
    # 全谱段光谱维中心波长位置矩阵
    [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
        simu_sample_wl(wl_beg_i, FWHM_i, N_sr_i, seg_w_i)
    # ILS
    c = FWHM_i / (2 * pow(2 * math.log(2, math.e), 0.5))
    # x = np.arange(-del_wl_i, del_wl_i + res_i, 1e-5)
    x = np.arange(-del_wl_i, del_wl_i + res_i, res_i)
    ils = m_ils.super_gaussian(x, [1, 0, c, ils_N_i])

    offset = []
    # 夫郎禾费吸收线附近各光谱维中心波长
    frhf_idex = m_math.find_closest(wl_sample_list, frhf_i)
    if frhf_idex == -1:
        return []
    if frhf_idex - int(seg_n / 2) < 0:
        wl_sample = wl_sample_list[0: frhf_idex + int(seg_n / 2)]
    else:
        wl_sample = wl_sample_list[frhf_idex - int(seg_n / 2): frhf_idex + int(seg_n / 2)]
    # print(frhf_i, wl_sample[int(seg_n / 2) - 1], wl_sample[int(seg_n / 2) + 1])

    # 夫郎禾费吸收线附近太阳光谱
    [wl_section, irrad_section] = m_solar.segment(solar_wl, solar_irrad, frhf_i, seg_w_t + del_wl_i * 2 + 0.5, res_i)

    irrad_p = scia.irrad_photon(wl_section, irrad_section)  # 太阳光谱辐照度转换为光子能量形式
    rad_v = scia.rad_view(irrad_p, m_band)  # 转换为系统入瞳处的光谱辐射亮度
    rad_conv = m_solar.ils_convolution1(ils, x, wl_sample, wl_section, rad_v, res_i)  # ILS卷积
    # rad_conv = scia.int_dn(wl_sample, rad_conv0, m_band)  # AD量化

    # 极小值初步寻峰
    e_peak = m_math.find_peak(rad_conv)
    # 选取极小值采样点左右选择 N_sr/2 * 13个采样点
    point_num = int(N_sr_i / 2 * 13)
    peak_bound = [int(e_peak - point_num / 2 + 1), int(e_peak + point_num / 2 + 1)]
    rad_conv_seg = rad_conv[peak_bound[0]: peak_bound[1]]
    wl_seg = wl_sample[peak_bound[0]: peak_bound[1]]
    rad_conv_seg_n = m_math.normalize(rad_conv_seg)  # 归一化(曲线归一化不改变峰形和峰位)
    return [wl_seg, rad_conv_seg_n]


if __name__ == '__main__':
    data_dict = get_solar_data(m_band)
    solar_wl = data_dict["solar_wl"]
    solar_irrad = data_dict["solar_irrad"]
    Frhf = data_dict["Frhf"]
    # 采样中心波长位置
    wl_beg = Def.Wl_Beg_List[m_band]
    # FWHM = FWHM_list[m_band]  # ABO2:0.04, WCO2:0.13, SCO2:0.16
    seg_w = Def.Seg_W_List[m_band]
    # ILS
    del_wl = Def.Del_Wl_List[m_band]  # ABO2:0.2, WCO2:0.5, SCO2:0.5
    res = Def.Res_List[m_band]  # ABO2:0.001, WCO2:0.00104, SCO2:0.00254
    SNR = Def.SNR_List[m_band]
    FWHM_test = [[0.025,0.050,0.005],[0.06,0.125,0.005],[0.09,0.155,0.005]]

    for (f, frhf) in zip(range(len(Frhf)), Frhf):
        plt.figure(figsize=(15,8))
        Def.Uncertainty = round(Def.Uncertainty, 3)
        SNR = int(SNR)
        ils_N = 2
        N_sr = 3
        ils_N = round(ils_N, 1)

        for FWHM in np.arange(0.08, 0.091, 0.01):
        # for ils_N in np.arange(1.5, 3, 0.3):
            ils_N = round(ils_N, 1)
            print(ils_N)
            # FWHM = 0.08
            FWHM = round(FWHM, 3)
            # 全谱段光谱维中心波长位置矩阵
            [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
                simu_sample_wl(wl_beg, FWHM, N_sr, seg_w)

            [wl_seg, rad_seg] = offset_cal(frhf, wl_beg, FWHM, N_sr, Def.Seg_W_List[m_band],
                                    del_wl, res, Def.Seg_W_T_List[m_band], SNR, ils_N, Def.Uncertainty)
            plt.plot(wl_seg, rad_seg, '.-', label = FWHM, linewidth=1)
        plt.legend()
        plt.show()

