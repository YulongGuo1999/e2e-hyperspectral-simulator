import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds


# 解析 intensity.dat (flag=0 or None) / irradiance.dat (flag=1)
# 返回光谱辐亮度 radiance[W/m^2/nm/sr]
def int_unpack(filename, flag=None):
    df = pds.read_table(filename, sep='\t', skiprows=3, header=None, encoding='utf-8')
    wl = []
    energy = []
    for i in range(len(df)):
        int_values = df[0][i].split()
        wl.append(np.float64(int_values[0]))
        energy.append(np.float64(int_values[1]))
    wl = np.array(wl)
    energy = np.array(energy)
    if flag == 1:
        return [wl, energy / math.pi]
    else:
        return [wl, energy]


def solar_unpack(filename):
    df = pds.read_table(filename, sep='\t', skiprows=7, header=None, encoding='utf-8')
    wl = []
    energy = []
    for i in range(len(df)):
        int_values = df[0][i].split()
        wl.append(np.float64(int_values[0]))
        energy.append(np.float64(int_values[1]))
    wl = np.array(wl)
    energy = np.array(energy)
    return [wl, energy]


# 解析 tape7
def tape7_unpack(filename):
    df = pds.read_table(filename, sep='\t', skiprows=11, header=None, encoding='utf-8')
    wl = []
    tran = []
    rad = []
    for i in range(len(df) - 1):
        int_values = df[0][i].split(" ")
        wl.append(1e7 / np.float64(int_values[1]))
        tran.append(np.float64(int_values[2]))
        rad.append(np.float64(int_values[10]))
    wl = np.array(wl)
    tran = np.array(tran)
    return [wl[::-1], tran[::-1], rad[::-1]]


# 光谱辐亮度[W/m^2/nm/sr]转换为光子辐射量形式[photon/s/m^2/um/sr]
def rad_photon(wl, radiance):
    radiance_p = []  # [W/m^2/nm/sr]
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        radiance_p.append(radiance[i]/1e3 / hv * 1E3)  # [photon/s/m^2/um]
    return np.array(radiance_p)


# 系统入瞳处的光谱辐射亮度 (考虑漫射板) [photon/s/m^2/um/sr]
def rad_view(radiance_p, band):
    view_date = 100

    # 计算日地距离因子R0
    def r_calculate(n):
        angle_year = 2 * np.pi * (n - 1) / 365
        R0 = 1.00011 + 0.034221 * math.cos(angle_year) + 0.00128 * math.sin(angle_year) \
             + 0.000719 * math.cos(2 * angle_year) + 0.0000077 * math.sin(2 * angle_year)
        return R0

    R = r_calculate(view_date)  # 日地距离因子
    theta = 45  # 仪器观测天顶角 60°
    BRDF = 0.1  # 漫反射板BRDF
    radiance_v = []
    for i in range(len(radiance_p)):
        radiance_v.append(radiance_p[i] * math.cos(theta / 180 * math.pi) / pow(R, 2) * BRDF)
    return radiance_v


# AD量化，仪器观测辐射功率 [photon/s/m^2/um/sr]转换为 DN值
def int_dn(wl, radiance_v, band):
    dynamic_range = [[0.03, 370.00],  # 动态范围 [W/m^2/um/sr]
                     [0.007, 60.67],
                     [0.003, 16.39]]
    dy_range = dynamic_range[band]
    bit = 14  # 14bit量化
    bit_num = pow(2, bit)
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    dn = []
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        dynamic_min = dy_range[0] / hv  # [photon/s/m^2/um/sr]
        dynamic_max = dy_range[1] / hv
        # print(dynamic_min, dynamic_max)
        dn_temp = round(radiance_v[i] / (dynamic_max - dynamic_min) * bit_num)
        dn.append(int(dn_temp))
    return dn


# 辐射校正，DN值转换为仪器观测辐射功率 [photon/s/m^2/um/sr]
def dn_int(wl, dn, band):
    dynamic_range = [[0.03, 370.00],  # 动态范围 [W/m^2/um/sr]
                     [0.007, 60.67],
                     [0.003, 16.39]]
    dy_range = dynamic_range[band]
    bit = 14  # 14bit量化
    bit_num = pow(2, bit)
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    radiance_v = []
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        dynamic_min = dy_range[0] / hv  # [photon/s/m^2/um/sr]
        dynamic_max = dy_range[1] / hv
        radiance_v_temp = dn[i] / bit_num * (dynamic_max - dynamic_min)
        radiance_v.append(radiance_v_temp)
    return radiance_v


def ils_convolution(ils_respon, ils_del_x, wl_from_sample, solar_wl, solar_irrad, res):
    int_conv = np.zeros(len(wl_from_sample), dtype=float)
    # 光谱维各中心波长位置范围与 ILS卷积
    for i in range(len(wl_from_sample)):
        ils_sum = np.sum(ils_respon)  # ILS积分
        wl_temp = wl_from_sample[i]
        ils_del = -ils_del_x[0]
        idex_min = np.argwhere(abs(solar_wl - (wl_temp - ils_del)) < res)[0][0]
        idex_max = np.argwhere(abs(solar_wl - (wl_temp + ils_del)) < res)[0][0]
        # 中心波长位置左右最大偏移波长范围内卷积
        # k = round((solar_wl[idex_min] - (wl_temp - ils_del))*1e5)
        if (abs(abs(solar_wl[idex_min] - (wl_temp - ils_del)) - 0.001)
                < abs(abs(solar_wl[idex_min] - (wl_temp - ils_del)) - 0.0)):
            idex_beg = idex_min + 1
        else:
            idex_beg = idex_min
        k = 0
        for j in range(idex_beg, idex_max):
            int_conv[i] += ils_respon[k] * solar_irrad[j]
            k += 1
        int_conv[i] /= ils_sum
    return int_conv


# @普朗克黑体辐射定律 波长wl_seg/nm  黑体温度KT/K
def Planck_radiance0(wl_seg_nm, KT):
    wl_seg_um = wl_seg_nm / 1e3  # 波长 um
    pi = np.pi
    h = 6.6256 * 1e-34  # 普朗克常量 W*s^2
    c = 2.997925 * 1e10  # 光速 cm*s^-1
    k = 1.38054 * 1e-23  # 玻尔兹曼常量 W*s*K^-1

    c1 = 2 * pi * h * pow(c, 2) * 1e16  # 第一辐射常数 W*cm^-2*um^4
    c2 = c * h / k * 1e4  # 第二辐射常数 um*K

    M_lam = (c1 / wl_seg_um ** 5) * \
            (1 / (np.exp(c2 / (wl_seg_um * KT)) - 1))  # 光谱辐射出射度 W*cm^-2*um^-1

    L_lam = M_lam / pi  # 光谱辐亮度 W*cm^-2*um^-1*sr-1
    L_lam_nm = L_lam * 10  # 光谱辐亮度 W*m^-2*nm^-1*sr-1
    L_lam_ph = L_lam / (h * c / wl_seg_um) * 10  # 光谱辐亮度 photon*s^-1*m^-2*nm^-1*sr-1

    plt.figure()
    plt.plot(wl_seg_um, L_lam * 1e3)
    plt.xlabel('wavelength / um')
    plt.ylabel('Irradiance / mW*cm^-2*um^-1*sr-1')
    plt.show()


# @普朗克黑体辐射定律 波长wl_seg/nm  黑体温度KT/K 衰减系数atten
def Planck_radiance(wl_seg_nm, KT, atten):
    wl_seg_um = wl_seg_nm / 1e3  # 波长 um
    pi = np.pi
    h = 6.6256E-34  # 普朗克常量 W*s^2
    c = 2.997925E14  # 光速 um*s^-1
    k = 1.38054E-23  # 玻尔兹曼常量 W*s*K^-1

    M = (2 * pi * h * pow(c, 2)) / (
            (wl_seg_um ** 5) * (np.exp(h * c / (wl_seg_um * k * KT))) - 1) * 1e8  # 辐射出射度 W*cm-2*um-1

    # plt.figure()
    # plt.plot(wl_seg_um, M*atten*1e4/pi)     # 辐照度 W*m-2*um-1*sr-1
    # plt.axvline(wl_seg_um[int(757 - 200)])
    # plt.axvline(wl_seg_um[int(1610 - 200)])
    # plt.axvline(wl_seg_um[int(2060 - 200)])
    # plt.axvline(wl_seg_um[int(2300 - 200)])
    # plt.xlabel('wavelength ($\mu$m)')
    # plt.ylabel('Irradiance (W$\cdot$cm$^{-2}\cdot\mu$m$^{-1}$)')
    # plt.show()

    return M * atten * 1e4 / pi  # 辐照度 W*m-2*um-1*sr-1


"""
@获取&修改CO2大气垂直廓线数据
"""


# 由.dat文件获取CO2廓线
def get_profile(filename):
    df = pds.read_table(filename, sep='\t', skiprows=3, header=None, encoding='utf-8')
    df.columns = ['No']
    df['z_km'] = None
    df['p_mb'] = None
    df['t_K'] = None
    df['VMR_ppm'] = None
    for i in range(len(df)):
        int_values = df['No'][i].split()
        df['No'][i] = int_values[0]
        df['z_km'][i] = int_values[1]
        df['p_mb'][i] = int_values[2]
        df['t_K'][i] = int_values[3]
        df['VMR_ppm'][i] = int_values[4]
    return df


# 修改CO2大气垂直廓线数据，输出到文件'./data/userdef_co2_.dat'
def profile_change(filename, xco2):
    df = pds.read_table(filename, sep='\t', skiprows=0, header=0, encoding='utf-8')
    altitude = df['z_km'].to_numpy()
    profile = df['VMR_ppm'].to_numpy()
    df['VMR_ppm'] = xco2
    # for i in range(len(df)):
    #     df['VMR_ppm'][i] = xco2
    out_filename = r'./data/userdef_co2_.dat'
    if os.path.isfile(out_filename):
        os.remove(out_filename)
    df.to_csv(path_or_buf=out_filename, sep=' ', header=True, index=False, na_rep='', float_format=None)


# @查找数组 array中值与 value偏差最小的元素下标
def find_closest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if abs(array[idx] - value) > 0.1:
        print("未找到接近值 " + str(value))
        return -1
    else:
        return idx


if __name__ == '__main__':
    print(rad_photon([765,765],[0.03,370]))
    print(rad_photon([1610,1610],[0.007,60.67]))
    print(rad_photon([2060,2060],[0.003,16.39]))
    print(rad_photon([2300,2300],[0.002,11.20]))
    filepath = 'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\XCO2\\'
    plt.figure(figsize=[12, 4])
    # filename = 'irradiance_SZA0_VA0_AA0_AL100.dat'
    # intensity = filepath + filename
    # [s_wl, s_rad] = solar_unpack(intensity)
    # s_pho = rad_photon(s_wl, s_rad)
    # plt.plot(s_wl, s_rad, linewidth=1, label='irradance')
    for xco2 in [430, 400]:
        # for SZA in [0, 30, 60, 90]:   # 太阳天顶角
        for SZA in [30]:
            # for VA in [0, 30, 60, 90]:    # 仪器观测角
            for VA in [0]:
                # for AA in [0, 90, 180]:   # 仪器观测方位角
                for AA in [0]:
                    # for AL in [10, 20, 50, 100, 'toa']:  # 输出高度
                    for AL in ['toa']:
                        filename = 'intensity_SZA{}_VA{}_AA{}_AL{}_xco{}.dat'.format(SZA, VA, AA, AL, xco2)
                        if AL == 'toa':
                            filename = 'intensity_SZA{}_VA{}_AA{}_{}_xco{}.dat'.format(SZA, VA, AA, AL, xco2)
                        intensity = filepath + filename
                        [s_wl, s_rad] = solar_unpack(intensity)
                        s_pho = rad_photon(s_wl, s_rad)
                        plt.plot(s_wl, s_pho, '-', linewidth=1,
                                 label='SZA{}_VA{}_AA{}_AL{}_xco{}'.format(SZA, VA, AA, AL, xco2))
                        # plt.ylim(0.5*1e20,1.78*1e20)
                        plt.xlabel('wavelength (nm)')
                        plt.ylabel('intensity (W/m$^{2}$/nm/sr)')
        plt.legend()
    # plt.show()

    mod_filepath = 'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\XCO2\ModData\\'
    plt.figure(figsize=[12, 4])
    for mod_xco2 in [420, 400, 360]:
        mod_filename = 'tape7_OH{}_ZA{}_xco{}'.format(100, 180, mod_xco2)
        intensity = mod_filepath + mod_filename
        [s_wl, s_trans, s_rad] = tape7_unpack(intensity)
        s_pho = rad_photon(s_wl, s_rad)
        plt.plot(s_wl, s_trans, '-', linewidth=1,
                 label='tape7_OH{}_ZA{}xco{}.dat'.format(100, 180, mod_xco2))
        # plt.ylim(0.5*1e20,1.78*1e20)
        plt.xlabel('wavelength (nm)')
        plt.ylabel('intensity (W/m$^{2}$/nm/sr)')
    plt.legend()
    plt.show()


    """
    # wl_seg_nm = np.arange(200, 2500, 1)
    # Planck_radiance(wl_seg_nm, 3500, 1.5 * 1e-4)
    solar_file = r'D:\VMware_Share\share\sciatran_from_xm\DATA_BASES\SPECTRA\SOLAR\solspec_modtran37.dat'
    [s_wl, s_rad] = solar_unpack(solar_file)
    wl_id0 = find_closest(s_wl, 758.0)
    wl_id1 = find_closest(s_wl, 772.0)
    s_wl = s_wl[wl_id0:wl_id1]
    s_rad = s_rad[wl_id0:wl_id1]

    filename001 = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_OUT\intensity001.dat'
    [wl001, irrad001] = int_unpack(filename001)
    filename = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_OUT\intensity.dat'
    [wl, irrad] = int_unpack(filename)

    plt.plot(wl, irrad, linewidth = '0.6')
    plt.plot(wl001, irrad001, linewidth='0.6')
    plt.plot(s_wl, s_rad,'r-', linewidth='0.6')
    # plt.plot(wl1, int,linewidth = '1.6')
    plt.xlabel("nm", size='12', fontweight='bold'), plt.ylabel("W/(m2*nm*sr)", size='12', fontweight='bold')
    plt.title("WCO2")
    plt.tight_layout()

    plt.show()
    """
