import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import m_csv
import m_ils
import m_tran

if __name__ == '__main__':
    rad_filename = r'E:\zfq\SD\初样_48.38__2024-04-23-20-13-28.csv'
    rad_t_filename = r'E:\zfq\SD_with_T_result_透过率\B1_48.38_Spectrum_rad_all.csv'
    dn_filename = r"E:\zfq\B1\全像素_b1_初样_48.38__2024-04-23-20-13-28_通道分离_2024-04-24-15-52-28.csv"
    dark_filename = r"E:\zfq\B1\全像素_b1_初样_back3__2024-04-23-19-45-09_通道分离_2024-04-24-15-52-42.csv"
    wl_filename = r"E:\zfq\B1_Spectrum_result_all.csv"
    mod_filename = r"./Data/tape7"  # observer_height=500m, length=5m
    mod001_filename = r'./Data/001tran.csv'  # 0.001nm插值

    samp_id = 240
    # DN值数据 (去除暗背景)
    dn = m_csv.dn_unpack(dn_filename)
    dark = m_csv.dn_unpack(dark_filename)
    dn_rem = (dn - dark)[samp_id]
    # DN值数据(考虑透过率)
    rad_t = m_csv.dnt_unpack(rad_t_filename)[samp_id]
    # 波长表数据
    wl_map = m_csv.wl_unpack(wl_filename)[samp_id]
    # modtran仿真数据
    # [mod_wl, mod_tran] = m_tran.tape7_unpack(mod_filename)
    # m_math.interpolate_001lar(mod_wl, mod_tran, "./001tran.csv")
    mod001_df = pds.read_table(mod001_filename, sep=',', skiprows=1, header=None, encoding='utf-8').values
    mod001_wl = mod001_df[:, 0]
    mod001_tran = mod001_df[:, 1]

    # 辐射计测量数据
    [wl, energy] = m_csv.sd_rad_unpack(rad_filename, 751, 769)

    # # 去除吸收取基线
    # energy_base = m_csv.baseline(wl_map, rad_t, mod001_wl[0], mod001_wl[-1])
    # energy_base1 = m_csv.baseline(wl, energy, mod001_wl[0], mod001_wl[-1])
    # # 辐射计测量数据 * modtran透过率
    # mod001_rad = energy_base*mod001_tran
    # mod001_rad1 = energy_base1 * mod001_tran

    wl_seg_nm = np.arange(mod001_wl[0], mod001_wl[-1] + 0.001, 0.001)
    M_base = m_tran.Planck_radiance(wl_seg_nm, 3260, 1.558 * 1e-4)
    mod001_rad = M_base * mod001_tran

    # 仿真积分球输出辐亮度数据与ILS卷积
    FWHM = 0.04
    del_wl = 0.2
    res = 0.001
    c = FWHM / (2 * pow(2 * math.log(2, math.e), 0.5))
    x = np.arange(-del_wl, del_wl + res, res)
    ils = m_ils.super_gaussian(x, [1, 0, c, 2.5])
    # ils_conv = m_tran.ils_convolution(ils, x, wl_map, mod001_wl, mod001_rad, res)  # ILS卷积

    plt.figure(figsize=[16, 5])
    plt.plot(wl_map[0:1240], dn_rem[0:1240], '.-',linewidth=0.5,markersize=4)
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.ylabel('DN', fontsize=12)
    plt.figure(figsize=[16, 5])
    # plt.plot(wl_map - 0.23, ils_conv, '-', linewidth=1)
    plt.plot(wl_seg_nm, M_base, label='Sphere Spectrum')
    plt.plot(mod001_wl - 1.0, mod001_rad,linewidth=0.8, label='Transmittance Spectrum')  # 辐射计实际测量值与 MODTRAN仿真值、测量DN值数据之间存在波长偏差
    plt.plot(wl, energy * 1e3, 'v-', markersize=8,label='Radiometer Measurement')
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.ylabel('Radiance (W$\cdot$m$^{-2}\cdot$um$^{-1}\cdot$sr$^{-1}$)', fontsize=12)
    plt.legend()
    # plt.figure(figsize=[12, 8])
    # plt.plot(wl_map, rad_t)
    plt.show()

    # [wl0, energy0] = m_csv.sd_rad_unpack(r'E:\zfq\SD\初样_48.38__2024-04-23-20-13-28.csv', 500, 2500)
    # wl_seg_nm = np.arange(500,2500,1)
    [wl0, energy0] = m_csv.sd_rad_unpack(r'E:\zfq\SD\初样_48.38__2024-04-23-20-13-28.csv', 700, 820)
    wl_seg_nm = np.arange(700, 820, 1)
    M = m_tran.Planck_radiance(wl_seg_nm, 3260, 1.558 * 1e-4)
    plt.figure()
    plt.plot(wl_seg_nm, M)
    plt.plot(wl0, energy0 * 1e3, 'rx')
    plt.show()







