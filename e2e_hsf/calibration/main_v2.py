import numpy as np
import pandas as pds
import matplotlib.pyplot as plt
import os
import SCIATRAN as scia
import math
import m_ils
import m_math
import m_solar
import sc_define as Def
import SNR_Cal
import m_figure

PLOT = 23
IS_Single = 0
OUT_file = 0
ADD_Noise = 0


# @获取高分辨率太阳光谱、夫郎禾费吸收线位置
def get_solar_data(band):
    # 三个波段太阳夫郎禾费吸收线位置
    def get_frhf(filepath):
        Frhf_position0 = pds.read_table(filepath, usecols=[0],
                                        sep=',', header=None, encoding='utf-8', dtype=float).values.reshape(-1)
        Frhf_flag = pds.read_table(filepath, usecols=[1],
                                   sep=',', header=None, encoding='utf-8', dtype=int).values.reshape(-1)
        Frhf_position = []
        for (p, f) in zip(Frhf_position0, Frhf_flag):
            if f >= 0:
                Frhf_position.append(p)
        return Frhf_position

    # Frhf_o2 = [758.812, 761.909, 764.238, 765.972, 767.178, 768.239, 770.110, 772.975, 774.486, 777.41]
    # Frhf_o2 = [758.812, 761.909, 764.238, 765.972, 767.178, 768.239, 770.110]
    Frhf_o2 = get_frhf('./solar/Kurucz/ABO2_frhf_position.csv')

    # Frhf_wco2 = [1596.44576, 1598.5128, 1600.21198, 1606.44183, 1612.03891, 1613.03379, 1619.02472]
    # Frhf_wco2 = [1612.039, 1613.034]  # 2,5
    Frhf_wco2 = get_frhf('./solar/Kurucz/WCO2_frhf_position.csv')

    # Frhf_sco2 = [2044.99884, 2054.42965, 2056.96095, 2058.98328, 2060.84445, 2063.53385, 2070.42751, 2074.2549]
    # Frhf_sco2 = [2045.0, 2054.431, 2056.96, 2058.983, 2063.533, 2070.422, 2074.254]
    # Frhf_sco2 = [2070.436]
    Frhf_sco2 = get_frhf('./solar/Kurucz/SCO2_frhf_position.csv')

    # Frhf_ch4 = [2281.421, 2283.873, 2285.217, 2297.118, 2315.095, 2317.055, 2322.67]
    Frhf_ch4 = get_frhf('./solar/Kurucz/CH4_frhf_position.csv')

    if band == 0:
        solar_irrad_filename = r'./solar/Kurucz/750-780nm_001res.csv'  # O2波段高分辨率太阳光谱数据
        m_Frhf = Frhf_o2
    elif band == 1:
        solar_irrad_filename = r'./solar/Kurucz/1590-1630nm_001res.csv'
        m_Frhf = Frhf_wco2
    elif band == 2:
        solar_irrad_filename = r'./solar/Kurucz/2035-2085nm_001res.csv'
        m_Frhf = Frhf_sco2
    elif band == 3:
        solar_irrad_filename = r'./solar/Kurucz/2270-2330nm_001res.csv'
        m_Frhf = Frhf_ch4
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


def m_plot0(m_frhf, m_wl_seg, m_rad_conv_seg, m_popt, flag=0):
    plt.plot(m_wl_seg, m_rad_conv_seg, 'ob', markersize=3, label='normalized signal')
    x_t = np.arange(m_wl_seg[0], m_wl_seg[-1], 0.001)
    if flag == 0:
        plt.plot(x_t, m_ils.gaussian(x_t, m_popt), 'k', label='fit', linewidth=1)
    elif flag == 1:
        plt.plot(x_t, m_ils.super_gaussian(x_t, np.append(m_popt, 2.5)), 'k', label='gaussian_fit', linewidth=1)
    plt.plot(m_popt[1], m_popt[0], 'r+', markersize=10, label='fit_peak')
    plt.axvline(m_frhf, color='blue', ls='--', linewidth=1, label='frhf_position')
    plt.legend()
    box = {
        'facecolor': 'white',
        'edgecolor': 'black',
        'boxstyle': 'round'
    }
    # plt.text(m_wl_seg[0], 0.98, 'frhf_position: {:.3f}\nfit_peak:   1612.0297\n  offset:    0.0093'
    #          .format(m_frhf, m_popt[1], abs(m_popt[1] - m_frhf)), fontsize=10,
    #          color="black", style="oblique", verticalalignment='center', bbox=box, ha="left", va="top")
    plt.text(m_wl_seg[0], 0.98, 'frhf_position: {:.3f}\nfit_peak:   {:.4f}\n  offset:    {:.4f}'
             .format(m_frhf, m_popt[1], abs(m_popt[1] - m_frhf)), fontsize=10,
             color="black", style="oblique", verticalalignment='center', bbox=box, ha="left", va="top")


def m_plot(m_frhf, m_wl_seg, m_rad_conv_seg, m_popt, flag=0):
    plt.plot(m_wl_seg, m_rad_conv_seg, 'ob', markersize=6, label='normalized signal')

    x_t = np.arange(m_wl_seg[0], m_wl_seg[-1], 0.001)
    if flag == 0:
        plt.plot(x_t, m_ils.gaussian(x_t, m_popt), 'k', linewidth=1, label='gaussian_fit')
    elif flag == 1:
        plt.plot(x_t, m_ils.super_gaussian(x_t, np.append(m_popt, 2.5)), 'k', label='gaussian_fit', linewidth=1)
    plt.plot(m_popt[1], m_popt[0], 'r+', markersize=10, label='fit_peak')

    plt.axvline(m_frhf, color='blue', ls='--', linewidth=1, label='frhf_position')
    box = {
        'facecolor': 'white',
        'edgecolor': 'black',
        'boxstyle': 'round'
    }
    if abs(m_popt[1] - m_frhf) < m_FWHM_Cal / 10:
        flag = 1
    elif m_FWHM_Cal / 10 < abs(m_popt[1] - m_frhf) < m_FWHM_Cal / 5:
        flag = 0
    elif abs(m_popt[1] - m_frhf) > m_FWHM_Cal / 5:
        flag = -1

    plt.text(m_wl_seg[0], 0.98, 'frhf_position: {:.3f}\nfit_peak:   {:.4f}\n  offset:    {:.4f}'
             .format(m_frhf, m_popt[1], abs(m_popt[1] - m_frhf)), fontsize=13,
             color="black", style="oblique", verticalalignment='center', bbox=box, ha="left", va="top")
    plt.legend()
    plt.ticklabel_format(useMathText=True)
    # plt.text(0.14, -0.19, '+2.06×10$^{3}$')


def m_plot1(m_frhf, m_wl_seg, m_rad_conv_seg, peak_fit):
    plt.plot(m_wl_seg, m_rad_conv_seg, 'o-k', linewidth=1, markersize=6, label='normalized signal')
    for (wl_i, rad_i) in zip(m_wl_seg, m_rad_conv_seg):
        plt.vlines(wl_i, 0, rad_i / np.max(m_rad_conv_seg), color='black', ls='--', linewidth=0.7)
    plt.vlines(peak_fit, 0, 1, color='r', linewidth=1.3, label='centroid_position')
    plt.vlines(m_frhf, 0, 1, color='blue', ls='--', linewidth=1.3, label='frhf_position')
    plt.ticklabel_format(useMathText=True)
    plt.tight_layout()
    plt.legend()
    box = {
        'facecolor': 'white',
        'edgecolor': 'black',
        'boxstyle': 'round'
    }
    plt.text(m_wl_seg[0], 0.92, 'frhf_position: {:.3f}\nfit_peak:   {:.4f}\n  offset:    {:.4f}'
             .format(m_frhf, peak_fit, abs(peak_fit - m_frhf)), fontsize=13,
             color="black", style="oblique", verticalalignment='center', bbox=box, ha="left", va="top")


def m_plot2(m_frhf, m_wl_seg, m_rad_conv_seg, x_f, y_f, peak_idx, peak_fit):
    plt.plot(m_wl_seg, m_rad_conv_seg, 'ob', markersize=6, label='normalized signal')
    plt.plot(x_f, y_f, 'k', linewidth=1, label='cubic spline')
    plt.plot(x_f[peak_idx], y_f[peak_idx], 'r+', markersize=12, label='fit_peak')
    plt.axvline(m_frhf, color='blue', ls='--', linewidth=1.2, label='frhf_position')
    plt.ticklabel_format(useMathText=True)
    plt.legend()
    plt.tight_layout()
    box = {
        'facecolor': 'white',
        'edgecolor': 'black',
        'boxstyle': 'round'
    }
    plt.text(m_wl_seg[0], 0.96, 'frhf_position: {:.3f}\nfit_peak:   {:.4f}\n  offset:    {:.4f}'
             .format(m_frhf, peak_fit, abs(peak_fit - m_frhf)), fontsize=13,
             color="black", style="oblique", verticalalignment='center', bbox=box, ha="left", va="top")


def spectral_band_analysis(wl_beg_i, FWHM_i, N_sr_i, seg_w_i, del_wl_i, res_i, ils_N_i, uncertainty_i, SNR_i):
    # 全谱段光谱维中心波长位置矩阵
    [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
        simu_sample_wl(wl_beg_i, FWHM_i, N_sr_i, seg_w_i)
    # ILS
    c = FWHM_i / (2 * pow(2 * math.log(2, math.e), 0.5))
    # x = np.arange(-del_wl_i, del_wl_i + res_i, 1e-5)
    x = np.arange(-del_wl_i, del_wl_i + res_i, res_i)
    ils = m_ils.super_gaussian(x, [1, 0, c, ils_N_i])
    # 全谱段分析
    irrad_p = scia.irrad_photon(solar_wl, solar_irrad)  # 太阳辐照度转换为光子能量形式
    rad_v = scia.rad_view(irrad_p, m_band)  # 考虑仪器观测参数
    irrad_conv = m_solar.ils_convolution1(ils, x, wl_sample_list, solar_wl, rad_v, res_i)  # ILS卷积
    irrad_dn = scia.int_dn(wl_sample_list, irrad_conv, m_band)  # AD量化
    irrad_dn_int = scia.dn_int(wl_sample_list, irrad_dn, m_band)  # 辐射校正

    rad_conv_seg_u = m_math.uncertainty(irrad_dn_int, uncertainty_i)  # 增加辐射定标不确定度
    rad_conv_seg_s = m_math.gaussian_noise(irrad_dn_int, SNR_i)  # 增加高斯随机噪声

    fig0, ax0 = plt.subplots(3, 1, figsize=(8, 8))
    ax0[0].plot(wl_sample_list, irrad_dn_int, '-', linewidth=1, markersize=3.2)
    ax0[0].set_xlabel('nm'), ax0[0].set_ylabel('photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$')
    ax0[0].text(0.02, 0.06, '(a)', ha="left", va="bottom", transform=ax0[0].transAxes)
    ax0[1].plot(wl_sample_list, rad_conv_seg_u, '-', linewidth=1, markersize=3.2)
    ax0[1].set_xlabel('nm'), ax0[1].set_ylabel('photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$')
    ax0[1].text(0.02, 0.06, '(b)', ha="left", va="bottom", transform=ax0[1].transAxes)
    ax0[2].plot(wl_sample_list, rad_conv_seg_s, '-', linewidth=1, markersize=3.2)
    ax0[2].set_xlabel('nm'), ax0[2].set_ylabel('photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$')
    ax0[2].text(0.02, 0.06, '(c)', ha="left", va="bottom", transform=ax0[2].transAxes)
    plt.tight_layout()

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    band_name = ["ABO2", "WCO2", "SCO2", "CH4"]
    ax[0, 0].set_title(band_name[m_band] + ": Solar Irradiance")
    ax[0, 0].set_xlabel('nm'), ax[0, 0].set_ylabel('photon/s/m^2/um')
    index0 = m_math.find_closest(solar_wl, wl_sample_list[0])
    index1 = m_math.find_closest(solar_wl, wl_sample_list[-1])
    solar_wl_section = solar_wl[index0 - 10: index1 + 10]
    solar_rad_section = irrad_p[index0 - 10: index1 + 10]
    ax[0, 0].plot(solar_wl_section, solar_rad_section, linewidth=1)
    for frhf in Frhf:
        idx = m_math.find_closest(solar_wl_section, frhf)
        if idx != -1:
            rad_section = solar_rad_section[idx - 5:idx + 5]
            idx_min = m_math.find_peak(rad_section)
            print(solar_wl_section[idx - 5 + idx_min])
            ax[0, 0].plot(solar_wl_section[idx], solar_rad_section[idx], 'rx')
    ax[0, 1].set_title(band_name[m_band] + ": Apparent Radiance")
    ax[0, 1].set_xlabel('nm'), ax[0, 1].set_ylabel('photon/s/m^2/um/sr')
    ax[0, 1].plot(solar_wl_section, rad_v[index0 - 10: index1 + 10], linewidth=1)
    ax[1, 0].set_title(band_name[m_band] + ": Convolution with Gaussian FWHM = " + str(FWHM_i))
    ax[1, 0].set_xlabel('nm'), ax[1, 0].set_ylabel('photon/s/m^2/um/sr')
    ax[1, 0].plot(wl_sample_list, irrad_conv, '.-', linewidth=1, markersize=3.2)
    ax[1, 1].set_title(band_name[m_band] + ": DN Value")
    ax[1, 1].set_xlabel('nm'), ax[1, 1].set_ylabel('DN')
    ax[1, 1].plot(wl_sample_list, irrad_dn, '.-', linewidth=1, markersize=3.2)
    plt.tight_layout()
    plt.show()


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
    [wl_section, irrad_section] = m_solar.segment(solar_wl, solar_irrad, frhf_i, seg_w_t + del_wl_i * 2 + 0.05, res_i)

    irrad_p = scia.irrad_photon(wl_section, irrad_section)  # 太阳光谱辐照度转换为光子能量形式
    rad_v = scia.rad_view(irrad_p, m_band)  # 转换为系统入瞳处的光谱辐射亮度
    rad_conv0 = m_solar.ils_convolution1(ils, x, wl_sample, wl_section, rad_v, res_i)  # ILS卷积
    rad_conv_dn = scia.int_dn(wl_sample, rad_conv0, m_band)  # AD量化
    rad_conv = scia.dn_int(wl_sample, rad_conv_dn, m_band)

    # plt.figure()
    # plt.plot(rad_conv,'.')
    # plt.show()
    # 极小值初步寻峰
    e_peak = m_math.find_peak(rad_conv)
    # 选取极小值采样点左右选择 N_sr/2 * 6个采样点
    point_num = int(N_sr_i / 2 * 6)
    peak_bound = [int(e_peak - point_num / 2 + 1), int(e_peak + point_num / 2 + 1)]
    rad_conv_seg6 = rad_conv[peak_bound[0]: peak_bound[1]]
    wl_seg6 = wl_sample[peak_bound[0]: peak_bound[1]]
    rad_conv_seg_n6 = m_math.normalize(rad_conv_seg6)  # 归一化(曲线归一化不改变峰形和峰位)
    rad_conv_seg_s6 = m_math.gaussian_noise(rad_conv_seg6, SNR_i)  # 增加高斯随机噪声
    rad_conv_seg_sn6 = m_math.normalize(rad_conv_seg_s6)  # 增加高斯随机噪声后归一化
    rad_conv_seg_u6 = m_math.uncertainty(rad_conv_seg6, uncertainty_i)  # 增加辐射定标不确定度
    rad_conv_seg_un6 = m_math.normalize(rad_conv_seg_u6)  # 增加辐射定标不确定度后归一化
    rad_conv_seg_su6 = m_math.uncertainty(rad_conv_seg_s6, uncertainty_i)  # 增加高斯随机噪声&辐射定标不确定度
    rad_conv_seg_sun6 = m_math.normalize(rad_conv_seg_su6)  # 增加高斯随机噪声&辐射定标不确定度后归一化

    # 选取极小值采样点左右选择 N_sr/2 * 9个采样点
    point_num = int(N_sr_i / 2 * 9)
    peak_bound = [int(e_peak - point_num / 2 + 1), int(e_peak + point_num / 2 + 1)]
    rad_conv_seg9 = rad_conv[peak_bound[0]: peak_bound[1]]
    wl_seg9 = wl_sample[peak_bound[0]: peak_bound[1]]
    rad_conv_seg_n9 = m_math.normalize(rad_conv_seg9)  # 归一化(曲线归一化不改变峰形和峰位)
    rad_conv_seg_s9 = m_math.gaussian_noise(rad_conv_seg9, SNR_i)  # 增加高斯随机噪声
    rad_conv_seg_sn9 = m_math.normalize(rad_conv_seg_s9)  # 增加高斯随机噪声后归一化
    rad_conv_seg_u9 = m_math.uncertainty(rad_conv_seg9, uncertainty_i)  # 增加辐射定标不确定度
    rad_conv_seg_un9 = m_math.normalize(rad_conv_seg_u9)  # 增加辐射定标不确定度后归一化
    rad_conv_seg_su9 = m_math.uncertainty(rad_conv_seg_s9, uncertainty_i)  # 增加高斯随机噪声&辐射定标不确定度
    rad_conv_seg_sun9 = m_math.normalize(rad_conv_seg_su9)  # 增加高斯随机噪声&辐射定标不确定度后归一化

    # 选取极小值采样点左右选择 N_sr/2 * 13个采样点
    point_num = int(N_sr_i / 2 * 13)
    peak_bound = [int(e_peak - point_num / 2 + 1), int(e_peak + point_num / 2 + 1)]
    rad_conv_seg13 = rad_conv[peak_bound[0]: peak_bound[1]]
    wl_seg13 = wl_sample[peak_bound[0]: peak_bound[1]]
    rad_conv_seg_n13 = m_math.normalize(rad_conv_seg13)  # 归一化(曲线归一化不改变峰形和峰位)
    rad_conv_seg_s13 = m_math.gaussian_noise(rad_conv_seg13, SNR_i)  # 增加高斯随机噪声
    rad_conv_seg_sn13 = m_math.normalize(rad_conv_seg_s13)  # 增加高斯随机噪声后归一化
    rad_conv_seg_u13 = m_math.uncertainty(rad_conv_seg13, uncertainty_i)  # 增加辐射定标不确定度
    rad_conv_seg_un13 = m_math.normalize(rad_conv_seg_u13)  # 增加辐射定标不确定度后归一化
    rad_conv_seg_su13 = m_math.uncertainty(rad_conv_seg_s13, uncertainty_i)  # 增加高斯随机噪声&辐射定标不确定度
    rad_conv_seg_sun13 = m_math.normalize(rad_conv_seg_su13)  # 增加高斯随机噪声&辐射定标不确定度后归一化

    if ADD_Noise == 0:
        fit_rad_conv6 = rad_conv_seg_n6
        fit_rad_conv9 = rad_conv_seg_n9
        fit_rad_conv13 = rad_conv_seg_n13
    elif ADD_Noise == 1:
        fit_rad_conv6 = rad_conv_seg_sn6
        fit_rad_conv9 = rad_conv_seg_sn9
        fit_rad_conv13 = rad_conv_seg_sn13
    elif ADD_Noise == 2:
        fit_rad_conv6 = rad_conv_seg_un6
        fit_rad_conv9 = rad_conv_seg_un9
        fit_rad_conv13 = rad_conv_seg_un13
    elif ADD_Noise == 3:
        fit_rad_conv6 = rad_conv_seg_sun6
        fit_rad_conv9 = rad_conv_seg_sun9
        fit_rad_conv13 = rad_conv_seg_sun13
    
    p_sg = [1, wl_seg13[int(point_num / 2)], c]
    popt_sg = m_math.fir_supergaussian_fit(wl_seg13, fit_rad_conv13, p_sg, FWHM_i, ils_N_i)  # 超高斯拟合寻峰(与卷积ILS同阶次)
    
    popt_cen = m_math.centroid_fit(wl_seg6, fit_rad_conv6)  # 质心法寻峰

    [x_f, y_f, peak_idx, popt_cubic] = m_math.cubic_spline_fit(wl_seg13, fit_rad_conv13)  # 三次样条函数拟合寻峰
    
    p_g = [1, wl_seg13[int(point_num / 2)], c]
    popt_g = m_math.fir_gaussian_fit(wl_seg13, fit_rad_conv13, p_g, FWHM_i)  # 高斯拟合寻峰

    peak_loc = popt_g[1]
    offset.append(frhf_i)  # 模拟太阳光谱夫郎禾费吸收峰位置
    offset.append(peak_loc)  # 高斯寻峰位置
    offset.append(peak_loc - frhf_i)
    closest_idex = m_math.find_closest(wl_sample_list, frhf_i)
    offset.append(closest_idex)  # 距离夫郎禾费吸收峰位置偏差最小光谱维下标
    offset.append(wl_sample_list[closest_idex])
    closest_01idex = m_math.find_closest(wl_sample_list_01res, peak_loc)
    offset.append(closest_01idex / 10)  # 光谱维下标（10倍分辨率插值中心波长）
    offset.append(wl_sample_list_01res[closest_01idex])
    offset.append(popt_cubic)       # 三次样条函数拟合寻峰位置
    offset.append(popt_cen)         # 质心法寻峰位置
    offset.append(popt_sg[1]-frhf_i)    # 超高斯寻峰位置

    if PLOT == 11:
        len_t = int(len(wl_section) / 4)
        wl_frhf = wl_section[len_t:len_t * 3]
        irrad_frhf = irrad_p[len_t:len_t * 3]
        min_peak = m_math.find_peak(irrad_frhf)
        frhf_x = wl_section[len_t + min_peak]
        frhf_y = irrad_p[len_t + min_peak]
        m_figure.plot_solar_frhf(wl_frhf, irrad_frhf, frhf_x, frhf_y)

        m_figure.plot_gaussian_fit(wl_seg13, fit_rad_conv13, popt_g, frhf_i, fit_type='gaussian')
        m_figure.plot_gaussian_fit(wl_seg13, fit_rad_conv13, np.append(popt_sg,ils_N_i), frhf_i,fit_type='super_gaussian')
        m_figure.plot_spline_fit(wl_seg13, fit_rad_conv13, x_f, y_f, peak_idx, popt_cubic, frhf_i)
        m_figure.plot_centroid_fit(wl_seg9, fit_rad_conv9, frhf_i, popt_cen)
        # plt.show()
        plt.close('all')

    if PLOT == 1:
        plt.figure(figsize=(6, 8))
        plt.subplot(311)
        len_t = int(len(wl_section) / 4)
        plt.plot(wl_section[len_t:len_t * 3], rad_v[len_t:len_t * 3])
        min_peak = m_math.find_peak(rad_v[len_t:len_t * 3])
        plt.plot(wl_section[len_t + min_peak], rad_v[len_t + min_peak], 'rx')
        plt.text(0.02, 0.06, '(a)', ha="left", va="bottom", transform=plt.subplot(311).transAxes)
        plt.ylabel('Solar Irradiance')
        plt.xlabel('Wavelength/nm')
        plt.subplot(312)
        plt.plot(wl_sample, rad_conv0, '.-')
        plt.text(0.02, 0.06, '(b)', ha="left", va="bottom", transform=plt.subplot(312).transAxes)
        plt.ylabel('DN')
        plt.xlabel('Wavelength/nm')
        plt.subplot(313)
        p0 = [1, wl_seg13[int(point_num / 2)], c]
        popt1 = m_math.fir_gaussian_fit(wl_seg13, fit_rad_conv13, p0, FWHM_i)  # 高斯拟合寻峰
        m_plot0(frhf_i, wl_seg13, fit_rad_conv13, popt1)
        plt.text(0.02, 0.06, '(c)', ha="left", va="bottom", transform=plt.subplot(313).transAxes)
        plt.ylabel('Normalized Signal')
        plt.xlabel('Wavelength/nm')
        plt.tight_layout()
        # plt.savefig('../图表/SCO2/SCO2_{0}_FWHM{1}_Nsr{2}.png'.format(frhf_i,FWHM_i,N_sr_i))
        plt.show()

    if (frhf_i == 1612.039 or frhf_i == 1613.034) and PLOT == 4:
        plt.figure(figsize=(6, 4))
        len_t = int(len(wl_section) / 4)
        plt.plot(wl_section[len_t:len_t * 3], rad_v[len_t:len_t * 3])
        min_peak = m_math.find_peak(rad_v[len_t:len_t * 3])
        plt.plot(wl_section[len_t + min_peak], rad_v[len_t + min_peak], 'rx', markersize=8)
        plt.ylabel('Solar Irradiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$)')
        plt.xlabel('Wavelength (nm)')
        plt.gca().yaxis.set_major_formatter(plt.ScalarFormatter(useMathText=True))
        plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
        # plt.title('Frhf_{}nm Solar Irradiance'.format(frhf_i))
        plt.tight_layout()
        plt.figure(figsize=(6, 4))
        plt.plot(wl_sample, rad_conv, '.-')
        plt.ylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$)')
        plt.xlabel('Wavelength (nm)')
        plt.gca().yaxis.set_major_formatter(plt.ScalarFormatter(useMathText=True))
        # plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
        # plt.title('Frhf_{}nm DN Values'.format(frhf_i))
        plt.tight_layout()
        plt.figure(figsize=(6, 4))
        p0 = [1, wl_seg13[int(point_num / 2)], c]
        popt1 = m_math.fir_gaussian_fit(wl_seg13, fit_rad_conv13, p0, FWHM_i)  # 高斯拟合寻峰
        m_plot0(frhf_i, wl_seg13, fit_rad_conv13, popt1)
        plt.ylabel('Normalized Signal')
        plt.xlabel('Wavelength (nm)')
        # plt.title('FWHM = {}nm'.format(FWHM_i))
        # plt.title('Frhf_{}nm Normalized Signal'.format(frhf_i))
        plt.tight_layout()
        # plt.savefig('../图表/SCO2/SCO2_{0}_FWHM{1}_Nsr{2}.png'.format(frhf_i,FWHM_i,N_sr_i))
        plt.show()

    if PLOT == 3:
        plt.figure(figsize=(16, 6))
        plt.subplot(311)
        plt.plot(solar_wl, scia.rad_view(scia.irrad_photon(solar_wl, solar_irrad), m_band))
        plt.axvline(frhf_i, color='r', ls='--', linewidth=1, )
        plt.subplot(323)
        plt.plot(wl_section, rad_v)
        plt.axvline(frhf_i, color='r', ls='--', linewidth=1, )
        plt.subplot(324)
        plt.plot(wl_sample, rad_conv, '.-')

    if PLOT == 3:
        # m_plot1(frhf_i, wl_seg6, fit_rad_conv6, peak_popt)
        plt.subplot(325)
        # m_plot(frhf_i, wl_seg13, rad_conv_seg_n13, popt20, 0)
        m_plot2(frhf_i, wl_seg9, fit_rad_conv9, x_f, y_f, peak_idx, peak_popt1)
        plt.subplot(326)
        m_plot(frhf_i, wl_seg13, fit_rad_conv13, popt2, 0)
        plt.tight_layout()
        plt.show()
    if frhf_i == 1596.446 and PLOT == 2:
        plt.figure(figsize=(8, 5))
        m_plot(frhf_i, wl_seg13, fit_rad_conv13, popt2, 0)
        plt.xlabel('Wavelength (nm)', fontsize=12)
        plt.ylabel('Normalized Signal', fontsize=12)
        # plt.plot(wl_section[int(2*len(rad_v)/5):int(3*len(rad_v)/5)], m_math.normalize(rad_v[int(2*len(rad_v)/5):int(3*len(rad_v)/5)]))
        plt.figure(figsize=(8, 5))
        m_plot1(frhf_i, wl_seg6, fit_rad_conv6, peak_popt)
        plt.figure(figsize=(8, 5))
        m_plot2(frhf_i, wl_seg13, fit_rad_conv13, x_f, y_f, peak_idx, peak_popt1)
        plt.xlabel('Wavelength (nm)', fontsize=12)
        plt.ylabel('Normalized Signal', fontsize=12)

        # plt.title(SNR_i)
        # plt.title('FWHM = {}nm'.format(FWHM_i),fontsize=13)
        plt.tight_layout()
        # plt.savefig('../图表/SCO2/SCO2_{0}_FWHM{1}_Nsr{2}.png'.format(frhf_i,FWHM_i,N_sr_i))
        plt.show()
    if frhf_i in [2045.0, 2054.431, 2056.96] and PLOT == 5:
        plt.figure(figsize=(8, 5))
        m_plot(frhf_i, wl_seg13, fit_rad_conv13, popt2, 0)
        # plt.plot(wl_section[int(2*len(rad_v)/5):int(3*len(rad_v)/5)], m_math.normalize(rad_v[int(2*len(rad_v)/5):int(3*len(rad_v)/5)]))
        plt.xlabel('Wavelength (nm)', fontsize=12)
        plt.ylabel('Normalized Signal', fontsize=12)
        plt.tight_layout()
        plt.show()


    return offset


def main_sys(flag):
    FWHM_test = np.append(np.arange(m_FWHM-0.020, m_FWHM+0.020 + 0.004, 0.004),m_FWHM_Cal)  # 分析当前光谱分辨率 ±0.2nm
    N_sr_test = np.append(np.arange(2, 4 + 0.2, 0.2), m_N_sr_Cal)       # 分析当前采样率 ±0.5
    ils_N_test = np.append(np.arange(2, 4+0.2, 0.2), m_ILS_n_Cal)   # 分析当前 ILS_n ±0.5

    def func(fwhm_i, N_sr_i, ils_N_i): 
        print(fwhm_i, N_sr_i, ils_N_i)   
        fwhm_i = round(fwhm_i, 4)
        ils_N_i = round(ils_N_i, 2)
        N_sr_i = round(N_sr_i, 2)
        Seg_W_T = 15*2/N_sr_i*fwhm_i    # 截取长度计算 (保证采样点个数)

        [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
            simu_sample_wl(m_wl_beg, fwhm_i, N_sr_i, m_seg_w)

        # spectral_band_analysis(m_wl_beg, fwhm_i, N_sr_i, m_seg_w, m_del_wl, m_res)

        for (f, frhf) in zip(range(len(Frhf)), Frhf):
            if IS_Single == 1:
                offset_sl = np.empty(shape=[len(Frhf), 10])
                offset_s = offset_cal(frhf, m_wl_beg, fwhm_i, N_sr_i, m_seg_w,
                                      m_del_wl, m_res, Seg_W_T, m_SNR, ils_N_i, m_Uncertainty)
                offset_sl[f] = offset_s
                print(offset_s)
            else:
                offset_l = np.empty(shape=[len(Frhf), int(fwhm_i / N_sr_i / m_res)*2, 10])  # int(fwhm_i / N_sr_i / m_res)*2+1
                offset_f = np.empty(shape=[int(fwhm_i / N_sr_i / m_res)*2, 10])
                for i in np.arange(-int(fwhm_i / N_sr_i / m_res), int(fwhm_i / N_sr_i / m_res)+1, 1):
                    wl_beg_t = m_wl_beg + i * m_res
                    offset_i = offset_cal(frhf, wl_beg_t, fwhm_i, N_sr_i, m_seg_w, m_del_wl,
                                            m_res, Seg_W_T, m_SNR, ils_N_i, m_Uncertainty)
                    print(offset_i)
                    offset_f[i] = np.array(offset_i)
                offset_l[f] = offset_f

            if OUT_file == 1:
                band_name = ['ABO2', 'WCO2', 'SCO2', 'CH4']
                out_folder_path = r'./Data_OUT/{0}_sg/FWHM{1}_Nsr{2}_SuperGussian{3}/' \
                    .format(band_name[m_band], fwhm_i, N_sr_i, ils_N_i, m_SNR)

                if not os.path.exists(out_folder_path):
                    os.makedirs(out_folder_path)
                out_file_path = out_folder_path + 'FWHM{0}_Frhf{1}.csv'.format(fwhm_i, frhf)
                header_name = ["frhf", "peak", "offset", "nearID", "nearWL", "near01ID", "near01WL", "cubic",
                                "centroid", "superGauss"]
                if os.path.isfile(out_file_path):
                    os.remove(out_file_path)
                pds.DataFrame(offset_l[f]).to_csv(out_file_path, header=header_name, index=False)
        np.set_printoptions(suppress=True)

    for fwhm_i in FWHM_test:
        for N_sr_i in N_sr_test:
            for ils_N_i in ils_N_test:
                if flag==1:
                    if fwhm_i != m_FWHM_Cal or N_sr_i != m_N_sr_Cal:
                        continue
                    else:
                        func(fwhm_i, N_sr_i, ils_N_i)
                elif flag==2:
                    if fwhm_i != m_FWHM_Cal or ils_N_i != m_ILS_n_Cal:
                        continue
                    else:
                        func(fwhm_i, N_sr_i, ils_N_i)
                elif flag==3:
                    if N_sr_i != m_N_sr_Cal or ils_N_i != m_ILS_n_Cal:
                        continue
                    else:
                        func(fwhm_i, N_sr_i, ils_N_i)
                else:
                    # 仅在标定参数下计算
                    if fwhm_i == m_FWHM_Cal and N_sr_i == m_N_sr_Cal and ils_N_i == m_ILS_n_Cal:
                        func(fwhm_i, N_sr_i, ils_N_i)
                    else:
                        continue


def main_random(flag):
    SNR_test = np.append(np.arange(m_SNR-100, m_SNR+100 + 20, 20), m_SNR_Cal)   # 分析当前信噪比 ±100
    Uncertainty_test = np.append(np.arange(m_Uncertainty-0.0005, m_Uncertainty+0.0025 + 0.0005, 0.0005), m_Uncertainty_Cal)    # 分析当前通道间辐射定标不确定度 -0.05%~+0.25%
        
    def func1(SNR_i, uncertainty_i):
        fwhm_i = round(m_FWHM_Cal, 4)
        ils_N_i = round(m_ILS_n_Cal, 2)
        N_sr_i = round(m_N_sr_Cal, 2)
        Seg_W_T = 15*2/N_sr_i*fwhm_i    # 截取长度计算 (保证采样点个数)

        Solar_SNR_i = round(SNR_Cal.snr_cal(m_band, SNR_i),0)  # 由典型能量下信噪比计算对日观测SNR
        print(f"SNR_ref: {SNR_i}, Solar SNR: {Solar_SNR_i}, Uncertaity: {uncertainty_i}")

        uncertainty_i = round(uncertainty_i, 4)

        [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
            simu_sample_wl(m_wl_beg, fwhm_i, N_sr_i, m_seg_w)

        for (f, frhf) in zip(range(len(Frhf)), Frhf):
            if IS_Single == 1:
                offset_sl = np.empty(shape=[len(Frhf), 10])
                offset_s = offset_cal(frhf, m_wl_beg, fwhm_i, N_sr_i, m_seg_w,
                                      m_del_wl, m_res, Seg_W_T, Solar_SNR_i, ils_N_i, uncertainty_i)
                offset_sl[f] = offset_s
                print(offset_s)
            else:
  
                offset_l = np.empty(shape=[len(Frhf), 400, 10])  # 信噪比/辐射定标不确定度
                offset_f = np.empty([400, 10])
                for i in range(400):
                    offset_i = offset_cal(frhf, m_wl_beg, fwhm_i, N_sr_i, m_seg_w, m_del_wl,
                                            m_res, Seg_W_T, Solar_SNR_i, ils_N_i, uncertainty_i)
                    print(offset_i)
                    offset_f[i] = np.array(offset_i)
                offset_l[f] = offset_f

            if OUT_file == 1:
                band_name = ['ABO2', 'WCO2', 'SCO2', 'CH4']
                out_folder_path = './Data_OUT/{0}_Random/FWHM{1}_Nsr{2}_SuperGussian{3}_SNRref{4}_Un{5}/'.format(band_name[m_band], fwhm_i, N_sr_i, ils_N_i, SNR_i, uncertainty_i)

                if not os.path.exists(out_folder_path):
                    os.makedirs(out_folder_path)
                out_file_path = out_folder_path + 'FWHM{0}_Frhf{1}.csv'.format(fwhm_i, frhf)
                header_name = ["frhf", "peak", "offset", "nearID", "nearWL", "near01ID", "near01WL", "cubic",
                               "centroid", "superGauss"]
                if os.path.isfile(out_file_path):
                    os.remove(out_file_path)
                pds.DataFrame(offset_l[f]).to_csv(out_file_path, header=header_name, index=False)
        np.set_printoptions(suppress=True)

    for SNR_i in SNR_test:
        for uncertainty_i in Uncertainty_test:
            if flag==1:
                if SNR_i != m_SNR_Cal:
                    continue
                else:
                    func1(SNR_i, uncertainty_i)
            else:
                if uncertainty_i != m_Uncertainty_Cal:
                    continue
                else:
                    func1(SNR_i, uncertainty_i)
    

if __name__ == '__main__':
    """
    if IS_Single == 1:
        m_band = 1
        data_dict = get_solar_data(m_band)
        solar_wl = data_dict["solar_wl"]
        solar_irrad = data_dict["solar_irrad"]
        Frhf_band = m_figure.get_typical_frhf(m_band)
    
        # 采样中心波长位置
        m_wl_beg = Def.Wl_Beg_Cal_List[m_band]    # 起始波长采用实测值
        m_seg_w = Def.Seg_W_Cal_List[m_band]  # 谱段宽度采用实测值
        # ILS
        m_del_wl = Def.Del_Wl_List[m_band]
        m_res = Def.Res_List[m_band]
        m_ILS_n = Def.ILS_N
        m_ILS_n_Cal = Def.ILS_N_Cal[m_band]  # 定标实测 ILS_n
        # SNR
        m_SNR = Def.SNR_List[m_band]
        m_SNR_Cal = Def.SNR_List_Cal[m_band]    # 定标实测 SNR
        m_Uncertainty = Def.Uncertainty
        m_Uncertainty_Cal = Def.Uncertainty_Cal[m_band]    # 定标实测 通道间辐射定标不确定度
        # FWHM
        m_FWHM = Def.FWHM_List[m_band]
        m_FWHM_Cal = Def.FWHM_Cal_List[m_band]
        # N_sr
        m_N_sr = Def.N_Sr
        m_N_sr_Cal = Def.N_Sr_Cal[m_band]
        
        fwhm_i = round(m_FWHM_Cal, 4)
        ils_N_i = round(m_ILS_n_Cal, 2)
        N_sr_i = round(m_N_sr_Cal, 2)
        Seg_W_T = 15*2/N_sr_i*fwhm_i    # 截取长度计算 (保证采样点个数)

        [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
            simu_sample_wl(m_wl_beg, fwhm_i, N_sr_i, m_seg_w)
        for frhf_i in Frhf_band:
            offset_cal(frhf_i, m_wl_beg, fwhm_i, N_sr_i, m_seg_w,m_del_wl, m_res, Seg_W_T, m_SNR, ils_N_i, m_Uncertainty)

    """
    for b in [0,1,2,3]:
        m_band = b
        data_dict = get_solar_data(m_band)
        solar_wl = data_dict["solar_wl"]
        solar_irrad = data_dict["solar_irrad"]
        Frhf = data_dict["Frhf"]
        # 采样中心波长位置
        m_wl_beg = Def.Wl_Beg_Cal_List[m_band]    # 起始波长采用实测值
        m_seg_w = Def.Seg_W_Cal_List[m_band]  # 谱段宽度采用实测值
        # ILS
        m_del_wl = Def.Del_Wl_List[m_band]
        m_res = Def.Res_List[m_band]
        m_ILS_n = Def.ILS_N
        m_ILS_n_Cal = Def.ILS_N_Cal[m_band]  # 定标实测 ILS_n
        # SNR
        m_SNR = Def.SNR_List[m_band]
        m_SNR_Cal = Def.SNR_List_Cal[m_band]    # 定标实测 SNR
        m_Uncertainty = Def.Uncertainty
        m_Uncertainty_Cal = Def.Uncertainty_Cal[m_band]    # 定标实测 通道间辐射定标不确定度
        # FWHM
        m_FWHM = Def.FWHM_List[m_band]
        m_FWHM_Cal = Def.FWHM_Cal_List[m_band]
        # N_sr
        m_N_sr = Def.N_Sr
        m_N_sr_Cal = Def.N_Sr_Cal[m_band]

        # spectral_band_analysis(m_wl_beg, m_FWHM_Cal, m_N_sr_Cal, m_seg_w, m_del_wl, m_res, m_ILS_n_Cal, 0.001,340)

        main_sys(1)
