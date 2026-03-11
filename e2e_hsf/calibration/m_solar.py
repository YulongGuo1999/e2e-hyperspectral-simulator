import numpy as np
import pandas as pds
import os
from scipy import interpolate
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
import m_math
import test
import math


# @太阳光谱辐照度 [W/m^2/nm]
def open_solar_irrad(filename):
    df = pds.read_table(filename, sep=',', skiprows=1, header=None, encoding='utf-8')
    df.columns = ['solar_wl', 'solar_irrad']
    # df.columns = ['solar_wl', 'solar_irrad', 'solar_irrad_p']
    solar_wl = df['solar_wl'].to_numpy()
    solar_irrad = df['solar_irrad'].to_numpy()
    # solar_irrad_p = df['solar_irrad_p'].to_numpy()
    return [solar_wl, solar_irrad]


# @查找谱段范围内夫郎禾费吸收峰位置
def find_solar_frhf(solar_wl, solar_irrad, wl_beg, wl_end, band):
    if band == 0:
        band_name = 'ABO2'
        rad_threshold = 0.08    # 极值法寻峰阈值
        width_threshold = 150
    elif band == 1:
        band_name = 'WCO2'
        rad_threshold = 0.03
        width_threshold = 150
    elif band == 2:
        band_name = 'SCO2'
        rad_threshold = 0.002
        width_threshold = 150
    elif band == 3:
        band_name = 'CH4'
        rad_threshold = 0.006
        width_threshold = 200   # 300*0.001nm宽度

    index0 = m_math.find_closest(solar_wl, wl_beg)
    index1 = m_math.find_closest(solar_wl, wl_end)
    solar_wl_section = solar_wl[index0 - 10: index1 + 10]
    solar_rad_section = solar_irrad[index0 - 10: index1 + 10]
    solar_frhf_wl = []
    solar_frhf_rad = []

    for id in range(width_threshold,len(solar_rad_section)-width_threshold):
        if solar_rad_section[id] <= np.min(solar_rad_section[id-width_threshold:id+width_threshold])\
                and np.max(solar_rad_section[id-width_threshold:id+width_threshold])-solar_rad_section[id]>rad_threshold:
            solar_frhf_rad.append(solar_rad_section[id])
            solar_frhf_wl.append(solar_wl_section[id])
    print(solar_frhf_wl)
    print(len(solar_frhf_wl))
    data_frhf = pds.DataFrame(solar_frhf_wl)
    data_frhf.to_csv('./solar/Kurucz/{}_frhf_position_new.csv'.format(band_name),index=False, header=False)
    # print(solar_frhf_rad)
    plt.figure(figsize=(10, 5))
    plt.plot(solar_wl_section,solar_rad_section,'-', lw=1)
    plt.plot(solar_frhf_wl, solar_frhf_rad,'xr')
    plt.show()


# 模拟光谱与 ILS卷积
def ils_convolution(delta_lambda, relative_response, wl_from_sample, wl_from_simu, solar_irrad):
    res = 0.001  # 模拟光谱分辨率
    int_conv = np.zeros(len(wl_from_sample), dtype=float)
    # 光谱维各中心波长位置范围与 ILS卷积
    for i in range(len(wl_from_sample)):
        del_temp = delta_lambda[i]
        rel_temp = relative_response[i]
        del_min = del_temp[0]
        del_max = del_temp[-1]
        ils = interpolate.interp1d(del_temp, rel_temp, kind='cubic')  # 3次样条函数插值拟合 ILS
        ils_sum = np.sum(ils(np.arange(del_min, del_max, res)))  # ILS积分

        wl_temp = wl_from_sample[i]
        # print(wl_from_simu,wl_temp)
        idex_min = np.argwhere(abs(wl_from_simu - (wl_temp + del_min)) < res)[0][0]
        idex_max = np.argwhere(abs(wl_from_simu - (wl_temp + del_max)) < res)[0][0]
        k = del_min
        # 中心波长位置左右最大偏移波长范围内卷积
        for j in range(idex_min, idex_max):
            int_conv[i] += ils(k) * solar_irrad[j]
            k += res
        int_conv[i] /= ils_sum
    return int_conv


def ils_convolution1(ils_respon, ils_del_x, wl_from_sample, solar_wl, solar_irrad, res):
    int_conv = np.zeros(len(wl_from_sample), dtype=float)
    # 光谱维各中心波长位置范围与 ILS卷积
    for i in range(len(wl_from_sample)):
        ils_sum = np.sum(ils_respon)  # ILS积分
        wl_temp = wl_from_sample[i]
        ils_del = -ils_del_x[0]
        # print(solar_wl, wl_temp - ils_del, wl_temp + ils_del)
        idex_min = np.argwhere(abs(solar_wl - (wl_temp - ils_del)) < res)[0][0]
        idex_max = np.argwhere(abs(solar_wl - (wl_temp + ils_del)) < res)[0][0]
        # print("****************", wl_temp, ils_del)
        # print("****************",solar_wl[idex_min],wl_temp - ils_del)
        # print(solar_wl[idex_max], wl_temp + ils_del)

        # 中心波长位置左右最大偏移波长范围内卷积
        # k = round((solar_wl[idex_min] - (wl_temp - ils_del))*1e5)
        if (abs(abs(solar_wl[idex_min] - (wl_temp - ils_del)) - 0.001)
                < abs(abs(solar_wl[idex_min] - (wl_temp - ils_del)) - 0.0)):
            idex_beg = idex_min + 1
        else:
            idex_beg = idex_min
        k = 0
        for j in range(idex_beg, idex_max):
            # k += round(abs(solar_wl[j+1]-solar_wl[j])*1e5)
            int_conv[i] += ils_respon[k] * solar_irrad[j]
            # print("**",wl_temp+ils_del_x[k], solar_wl[j], abs(wl_temp+ils_del_x[k]-solar_wl[j]),ils_respon[k])
            # print("**", ils_del_x[k], wl_temp-solar_wl[j])
            k += 1
        int_conv[i] /= ils_sum
    return int_conv


# @取夫郎禾费吸收线左右 1nm范围光谱
def segment(solar_wl, solar_irrad, frhf_point, seg_range, res):
    id_range = int(seg_range / res)
    idex = np.argwhere(abs(solar_wl - frhf_point) < res)[0][0]
    wl_section = solar_wl[int(idex - id_range / 2): int(idex + id_range / 2)]
    irrad_section = solar_irrad[int(idex - id_range / 2): int(idex + id_range / 2)]
    return [wl_section, irrad_section]


# @将太阳光谱辐照度利用七点拉格朗日插值成 0.001nm分辨率
def solar_irrad_001lar(filename, out_filename):
    [m_solar_wl, m_solar_irrad] = open_solar_irrad(filename)

    # [m_solar_wl, m_solar_irrad] = test.open_sd(filename)

    wl_beg_0 = round(m_solar_wl[1] * 1e3) / 1e3
    wl_end_0 = round(m_solar_wl[-4] * 1e3) / 1e3
    length = int(round(wl_end_0 - wl_beg_0) * 1e3)
    wl_l = np.zeros(length)
    irrad_l = np.zeros(length)
    for i in range(2, len(m_solar_wl) - 6, 5):
        wl_beg = round(m_solar_wl[i - 1] * 1e3) / 1e3
        wl_end = round(m_solar_wl[i + 4] * 1e3) / 1e3

        sample_temp_wl = m_solar_wl[i - 2: i + 5]
        sample_temp = m_solar_irrad[i - 2: i + 5]
        # print(sample_temp_wl)
        # print(wl_beg,wl_end)

        x = np.arange(wl_beg, wl_end, 0.001)
        # print(x)
        y_lagr = [0 for j in range(len(x))]
        # print(len(x),len(y_lagr))
        for i in range(len(x)):
            y_lagr[i] = m_math.Lagrange(sample_temp_wl, sample_temp, x[i])
        print(x, y_lagr)
        for (i, x_i) in zip(range(len(x)), x):
            idex = round((x_i - wl_beg_0) * 1000)
            # print(x_i-wl_beg_0,idex)
            wl_l[idex] = format(x_i, '.4f')
            irrad_l[idex] = y_lagr[i]
        np.set_printoptions(threshold=np.inf)
        # print(np.array(irrad_l))
    solar_dataframe = {"nm": wl_l,
                       "W/m^2/nm": irrad_l}
    # solar_dataframe = {"wav": wl_l,
    #                    "mean": irrad_l}
    data = pds.DataFrame(solar_dataframe)
    data.to_csv(out_filename, sep=',', float_format=None, header=True, index=False, encoding='utf-8')

    # [m_solar_wl_1, m_solar_irrad_1] = open_solar_irrad(out_filename)
    # length1 = len(m_solar_wl_1)
    # for i in range(length1-1):
    #     if round((m_solar_wl_1[i+1] - m_solar_wl_1[i])*1e3) != 1:
    #         print("NONE",m_solar_wl_1[i+1],round((m_solar_wl_1[i+1] - m_solar_wl_1[i])*1e3))
    #     if m_solar_wl_1[i] == 0 or m_solar_irrad_1[i] == 0:
    #         print("NONE",round((m_solar_wl_1[i+1] - m_solar_wl_1[i])*1e3))
    # beg = 0
    # beg1 = 0
    # for i in range(10):
    #     end = int(beg + length/10)
    #     end1 = int(beg1 + length1 / 10)
    #     plt.figure()
    #     plt.plot(m_solar_wl[beg:end], m_solar_irrad[beg:end],'r.',markersize=5)
    #     plt.plot(m_solar_wl_1[beg1:end1], m_solar_irrad_1[beg1:end1],'b.',markersize=2)
    #     beg = int(beg+length/10)
    #     beg1 = int(beg1+length1 / 10)
    #     plt.show()


# @从原始太阳光谱辐照度文件中提取谱段
def solar_irrad_extract(filename, skipnrows, wl_beg, wl_end):
    df = pds.read_table(filename, sep='\t', skiprows=skipnrows, header=None, encoding='utf-8')
    df.columns = ['wl']
    df['irrad'] = None
    # df['irrad_p'] = None
    for i in range(len(df)):
        irvalues = df['wl'][i].split()
        df['wl'][i] = np.float64(irvalues[0])
        df['irrad'][i] = np.float64(irvalues[2])
        # df['irrad_p'][i] = np.float64(irvalues[1])
    wl = df['wl'].to_numpy()
    irrad = df['irrad'].to_numpy()
    # irrad_p = df['irrad_p'].to_numpy()
    beg_index = m_math.find_closest(wl, wl_beg)
    end_index = m_math.find_closest(wl, wl_end)
    wl_section = wl[beg_index: end_index]
    irrad_section = irrad[beg_index: end_index]
    # irrad_p_section = irrad_p[beg_index: end_index]
    return [wl_section, irrad_section]


# @普朗克黑体辐射定律 波长wl_seg/nm  黑体温度KT/K
def Planck_radiance(wl_seg_nm, KT):
    wl_seg_um = wl_seg_nm / 1e3     # 波长 um
    pi = np.pi
    h = 6.6256 * 1e-34  # 普朗克常量 W*s^2
    c = 2.997925 * 1e10  # 光速 cm*s^-1
    k = 1.38054 * 1e-23  # 玻尔兹曼常量 W*s*K^-1

    c1 = 2 * pi * h * pow(c, 2) * 1e16  # 第一辐射常数 W*cm^-2*um^4
    c2 = c * h / k * 1e4  # 第二辐射常数 um*K

    M_lam = (c1 / wl_seg_um ** 5) * \
            (1 / (np.exp(c2 / (wl_seg_um * KT)) - 1))  # 光谱辐射出射度 W*cm^-2*um^-1

    L_lam = M_lam / pi      # 光谱辐亮度 W*cm^-2*um^-1*sr-1
    L_lam_nm = L_lam * 10   # 光谱辐亮度 W*m^-2*nm^-1*sr-1
    L_lam_ph = L_lam / (h * c / wl_seg_um) * 10   # 光谱辐亮度 photon*s^-1*m^-2*nm^-1*sr-1

    plt.figure()
    plt.plot(wl_seg, L_lam_ph)
    plt.xlabel('wavelength / nm')
    plt.ylabel('Irradiance / photon*s^-1*m^-2*nm^-1*sr-1')
    plt.show()


# (W*m^-2*um^-1*sr-1,nm) 换算(photon*s^-1*m^-2*um^-1*sr-1)
def unit_conversion(irrad, wavelength):
    wl_seg_um = wavelength / 1e9     # 波长 m
    h = 6.6256 * 1e-34  # 普朗克常量 W*s^2
    c = 2.997925 * 1e8  # 光速 m*s^-1
    return irrad / (h * c / wl_seg_um)   # 光谱辐亮度 photon*s^-1*m^-2*um^-1*sr-1


if __name__ == '__main__':
    # solar_irrad_001lar(r'./solar/Kurucz/2270-2330nm.csv',r'./solar/Kurucz/2270-2330nm_001res.csv')

    df0 = pds.read_table(r'./solar/Kurucz/2270-2330nm.csv', sep=',', skiprows=1, header=None, encoding='utf-8').values
    wl0 = df0[:,0]
    rad0 = df0[:,1]
    df1 = pds.read_table(r'./solar/Kurucz/2270-2330nm_001res.csv', sep=',', skiprows=1, header=None, encoding='utf-8').values
    wl1 = df1[:,0]
    rad1 = df1[:,1]
    print(m_math.find_peak(wl1), df1[:,0][m_math.find_peak(wl1)])
    plt.figure()
    plt.plot(wl0,rad0,'rx')
    plt.plot(wl1,rad1,'.')
    plt.show()

    # print(unit_conversion(96, 765.0))
    # wl_seg = np.arange(1595, 1625, 0.01)
    # KT = 6000
    # Planck_radiance(wl_seg, KT)
    # KT = 1000
    # Planck_radiance(wl_seg, KT)
    # KT = 6000
    # Planck_radiance(wl_seg, KT)
    # solar_filename = r'./solar/SAO2010/sao2010.solref.converted.txt'
    # out_filename = r'./solar/SAO2010/750-780nm_01res.csv'
    # [wl_section, irrad_section] = solar_irrad_extract(solar_filename, 5, 750, 780)
    # solar_dataframe = {"nm":wl_section,
    #                    "W/m^2/nm":irrad_section}
    # data = pds.DataFrame(solar_dataframe)
    # data.to_csv(out_filename, sep=',', float_format=None, header=True, index = False, encoding='utf-8')
