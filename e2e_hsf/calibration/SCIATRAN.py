import numpy as np
import pandas as pds
import os
import math
from scipy import interpolate
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure

"""
辐射强度intensity.dat数据处理
"""


# 解析 intensity.dat
def int_unpack(filename):
    df = pds.read_table(filename, sep='\t', skiprows=3, header=None, encoding='utf-8')
    df.columns = ['wl']
    df['intensity'] = None
    for i in range(len(df)):
        int_values = df['wl'][i].split()
        df['wl'][i] = np.float64(int_values[0])
        df['intensity'][i] = np.float64(int_values[1])
    wl = df['wl'].to_numpy()
    intensity = df['intensity'].to_numpy()
    return [wl, intensity]


# 太阳光谱辐照度转换为光子辐射量形式 [W/m^2/nm] -> [photon/s/m^2/um]
def irrad_photon(wl, irradiance):
    irradiance_p = []  # [W/m^2/nm/sr]
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        irradiance_p.append(irradiance[i] / hv * 1E3)  # [photon/s/m^2/um]
    return irradiance_p


# 系统入瞳处的光谱辐射亮度 (考虑漫射板) [photon/s/m^2/um/sr]
def rad_view(irradiance_p, band):
    view_date = 100
    R = r_calculate(view_date)  # 日地距离因子
    theta = 45  # 仪器观测天顶角 60°
    BRDF = 0.1  # 漫反射板BRDF
    radiance_v = []
    for i in range(len(irradiance_p)):
        radiance_v.append(irradiance_p[i] * math.cos(theta/180*math.pi) / pow(R, 2) * BRDF)
    return radiance_v


# AD量化，仪器观测辐射功率 [photon/s/m^2/um/sr]转换为 DN值
def int_dn(wl, radiance_v, band):
    dynamic_range = [[0.03, 370.00],     # 动态范围 [W/m^2/um/sr]
                     [0.007, 60.67],
                     [0.003, 16.39],
                     [0.002, 11.20]]

    dy_range = dynamic_range[band]
    bit = 14  # 14bit量化
    bit_num = pow(2,bit)
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    dn = []
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        dynamic_min = dy_range[0] / hv  # [photon/s/m^2/um/sr]
        dynamic_max = dy_range[1] / hv
        # print(dynamic_min, dynamic_max)
        dn_temp = round(radiance_v[i]/(dynamic_max-dynamic_min)*bit_num)
        dn.append(int(dn_temp))
    return dn


# 辐射校正，DN值转换为仪器观测辐射功率 [photon/s/m^2/um/sr]
def dn_int(wl, dn, band):
    dynamic_range = [[0.03, 370.00],     # 动态范围 [W/m^2/um/sr]
                     [0.007, 60.67],
                     [0.003, 16.39],
                     [0.002, 11.20]]
    dy_range = dynamic_range[band]
    bit = 14  # 14bit量化
    bit_num = pow(2,bit)
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    radiance_v = []
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        dynamic_min = dy_range[0] / hv  # [photon/s/m^2/um/sr]
        dynamic_max = dy_range[1] / hv
        radiance_v_temp = dn[i]/bit_num*(dynamic_max-dynamic_min)
        radiance_v.append(radiance_v_temp)
    return radiance_v


# 计算日地距离因子R0
def r_calculate(n):
    angle_year = 2 * np.pi * (n - 1) / 365
    R0 = 1.00011 + 0.034221 * math.cos(angle_year) + 0.00128 * math.sin(angle_year) \
         + 0.000719 * math.cos(2 * angle_year) + 0.0000077 * math.sin(2 * angle_year)
    return R0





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
def profile_change(filename):
    df = get_profile(filename)
    altitude = df['z_km'].to_numpy()
    profile = df['VMR_ppm'].to_numpy()
    for i in range(len(df)):
        df['VMR_ppm'][i] = float(profile[i]) + 300
    out_filename = r'./data/userdef_co2_.dat'
    if os.path.isfile(out_filename):
        os.remove(out_filename)
    df.to_csv(path_or_buf=out_filename, sep='\t', header=True, index=False, na_rep='', float_format=None)
