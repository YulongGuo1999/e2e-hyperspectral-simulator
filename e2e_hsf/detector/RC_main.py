import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_GAS
import RC_define
import RC_profiles
import RC_weight


def def_co2pro():
    # @ 自定义CO2廓线 (高度网格及其余廓线采用 usstandard.dat)
    fp = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\USER_PROFILES\RC\usstandard\\'
    us_fn = fp + 'usstandard.dat'
    obj = RC_profiles.ProFile(us_fn)
    z_grid = [0, 2, 7, 12, 30, 120]
    # co2_grid = [0, 0, 0, 0, 0, 0]
    co2_grid = [444,
436,
426,
421.5,
408,
408]  # 碳源 Source
    # co2_grid = [404, 411, 417, 419.5, 408, 408]   # 碳汇 Sink
    # co2_grid = [420, 420, 420, 420, 408, 408]   # 碳中性 Neutral
    obj.userdef_co2(z_grid, co2_grid)
    print(np.asarray(co2_grid))
    print(obj.xco2)
    obj.plt_pro()
    obj.out_PROFILE(fp + 'Source\\usstandard_xco{:.4f}.dat'.format(obj.xco2))

    # co2_vmr = obj.m_PROFILE['CO2_VMR[ppm]']
    # m_XCO2 = ''
    # for i in np.arange(0, 1, 1):
    #     obj.m_PROFILE['CO2_VMR[ppm]'] = co2_vmr * (1 + i * 0.005)
    #     xco2 = obj.xco2_cal()
    #     m_XCO2 = m_XCO2 + '%.4f,' % xco2
    #     obj.out_PROFILE(fp + 'Source\\usstandard_xco{:.4f}.dat'.format(xco2))
    # print(m_XCO2)
    # f = open(fp + '\\US\\XCO2.txt', "w")
    # f.write(m_XCO2)
    # f.close()
    # obj.m_PROFILE['CO2_VMR[ppm]'] = 0
    # obj.out_PROFILE(fp + '\\US\\usstandard_xco{:.2f}.dat'.format(0.00))


def del_xco2(_WF_Filepath, _del_trans, bg_xco2):
    obj_gas = RC_GAS.GAS2(_WF_Filepath, True)
    obj_wf = RC_weight.Weight(_WF_Filepath, 8)

    df_wf = obj_gas.ILS_Conv('WCO2', obj_wf._BandWFSum['WCO2']['co2'], 'WAVELEN', 'WF')
    wl_gas = df_wf['WAVELEN']
    wf_gas = df_wf['WF']  # ILS卷积后 co2总吸收权重函数
    df_irrad = obj_gas.ILS_Conv('WCO2', obj_gas.get_BandIrrad()['WCO2'], 'WAVELEN', 'IRRAD')
    wl_gas = df_irrad['WAVELEN']
    irrad_gas = df_irrad['IRRAD']  # ILS卷积后太阳光谱辐照度
    # 透过率权重计算
    WFTrans_gas = wf_gas / (irrad_gas / math.pi * math.cos(RC_define.SZA) * RC_define.Albedo)
    WFTrans_gas_nor = WFTrans_gas / np.sum(WFTrans_gas)
    # XCO2误差计算
    # del_rel = np.average((_del_trans / WFTrans_gas))
    # del_rel = np.sum((_del_trans / WFTrans_gas)*WFTrans_gas_nor)
    del_rel = np.sum(abs(_del_trans)) / np.sum(WFTrans_gas)
    # del_rel = np.sum(WFTrans_gas*_del_trans)/np.sum(WFTrans_gas*WFTrans_gas)  # Yokota.T et al(2003)
    # 计算时应仅考虑CO2吸收峰部分的影响，而非全谱段
    P_id = []
    N_id = []
    for id in range(len(_del_trans)):
        if _del_trans[id] * WFTrans_gas[id] > 0:
            P_id.append(id)
        else:
            N_id.append(id)
    del_rel_P = np.sum(_del_trans[P_id]) / np.sum(WFTrans_gas[P_id])
    del_rel_N = np.sum(_del_trans[N_id]) / np.sum(WFTrans_gas[N_id])

    del_xco2 = del_rel * bg_xco2

    plt.figure(figsize=[16, 4])
    plt.subplot(131)
    plt.title('WF_Trans: BG_XCO2={}ppm'.format(bg_xco2))
    plt.plot(wl_gas, WFTrans_gas, '.-', linewidth=0.5, markersize=4)
    plt.subplot(132)
    plt.title('WF_Trans (Nor): BG_XCO2={}ppm'.format(bg_xco2))
    plt.plot(wl_gas, WFTrans_gas_nor, '.-', linewidth=0.5, markersize=4)
    plt.figure(figsize=[8, 4])
    plt.title('Del_Trans: BG_XCO2={}ppm'.format(bg_xco2))
    plt.plot(wl_gas, _del_trans, '.-', linewidth=0.5, markersize=4)
    plt.plot(wl_gas, WFTrans_gas * del_rel, '.-', linewidth=0.5, markersize=4)
    plt.figure(figsize=[8, 4])
    plt.title("del_rel_P{}".format(del_rel_P))
    plt.plot(wl_gas, _del_trans, '.-', linewidth=0.5, markersize=4)
    plt.plot(wl_gas, WFTrans_gas * 0.0015, '.-', linewidth=0.5, markersize=4)
    plt.plot(wl_gas[P_id], WFTrans_gas[P_id] * 0.0015, 'rx')
    plt.figure(figsize=[8, 4])
    plt.title("del_rel_N{}".format(del_rel_N))
    plt.plot(wl_gas, _del_trans, '.-', linewidth=0.5, markersize=4)
    plt.plot(wl_gas, WFTrans_gas * del_rel_N, '.-', linewidth=0.5, markersize=4)
    plt.plot(wl_gas[N_id], WFTrans_gas[N_id] * del_rel_N, 'rx')

    plt.figure(figsize=[6, 8])
    plt.subplot(211)
    plt.plot(wl_gas, _del_trans / WFTrans_gas * WFTrans_gas_nor, '.-', linewidth=0.5, markersize=4)
    plt.title('Del_Rel: aver={:.8f}'.format(del_rel))
    plt.subplot(212)
    plt.plot(wl_gas, _del_trans / WFTrans_gas * WFTrans_gas_nor * bg_xco2, '.-', linewidth=0.5, markersize=4)
    plt.title('Del_XCO2: aver_del={:.6f}ppm,  aver_all={:.6f}ppm'.format(del_xco2, del_xco2 + bg_xco2))
    plt.show()


m_xco2 = [397.0832, 399.1731, 401.2630, 403.3529, 405.4428, 407.5328, 409.6227, 411.7126, 413.8025, 415.8924,
          417.9823, 420.0722, 422.1621, 424.2520, 426.3420, 428.4319, 430.5218, 432.6117, 434.7016, 436.7915, 438.8814]
if __name__ == '__main__':
    def_co2pro()
    rootPath = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\RC_WF_test3\\'
    WF_Filepath = rootPath + 'xco417.98\\'
    Rad_Filepath = rootPath + 'xco417.98\\'
    # 各透过率曲线需减去XCO2=0.00ppm时的透过率曲线, 以去除H2O、温度等对透过率曲线的影响, 从而使透过率曲线仅保留CO2影响部分
    Rad0_Filepath = rootPath + 'xco0.00\\'
    Rad0_test = Rad0_Filepath + '\\WCO2_Radiance.csv'
    df0 = pds.read_table(Rad0_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    Trans0 = df0[3]

    # 评价不同量级XCO2, 检测模型精度（可针对碳源、碳汇、碳中性区域分别分析）
    # obj_gas = RC_GAS.GAS2(Rad_Filepath, True)
    # rad_gas1 = obj_gas.get_BandRad()['WCO2']['TRANS']
    # Rad_Filepath = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\RC_WF_test3\xco422.16\\'
    # obj_gas = RC_GAS.GAS2(Rad_Filepath, True)
    # rad_gas2 = obj_gas.get_BandRad()['WCO2']['TRANS']
    # del_xco2(WF_Filepath, rad_gas2 - rad_gas1, 417.9823)

    # 评价ILS差异产生影响（可采用副极地、热带、中纬度不同温度、压力、水汽廓线；不同太阳高度角、地表反照率）
    # ILS对于观测辐射变化量的影响存在正负，考虑分别计算正向影响与负向影响，最终影响以±XCO2的形式表述
    # Rad_test = Rad_Filepath + '\\WCO2_Radiance.csv'
    # df = pds.read_table(Rad_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # trans0 = df[3]
    # Rad_test = Rad_Filepath + '\\WCO2_Radiance_ILS202.csv'
    # df = pds.read_table(Rad_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # trans1 = df[3]
    # del_xco2(WF_Filepath, -(trans0 - trans1), 417.9823)

    # 评价信噪比&&通道间相对辐射定标不确定度影响(可针对不同太阳高度角、地表反照率、采用SNR计算各情况下真实值)
    # 绘制太阳天顶角&地表反照率——XCO2误差曲线(分析在标称信噪比水平SZA=60，Albedo=0.05&&SNR=340水平下，各SZA、Albedo对XCO2误差影响)
    # Rad_test = Rad_Filepath + '\\WCO2_Radiance.csv'
    # df = pds.read_table(Rad_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # trans = df[3]
    # SNR_test = Rad_Filepath + '\\WCO2_SNR.csv'
    # df_snr = pds.read_table(SNR_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # SNR = df_snr[1]  # 信噪比曲线
    # plt.figure()
    # plt.plot(SNR)
    # plt.show()
    # inter_channel_RCU = np.full(len(SNR), 0.001)  # 通道间相对辐射定标不确定度
    # syn_un = np.sqrt(np.asarray(pow(1 / SNR, 2) + pow(inter_channel_RCU, 2)))
    # print(syn_un)
    # del_xco2(WF_Filepath, (Trans0 - trans) * syn_un, 417.9823)

    # 评价光谱偏移对XCO2计算影响(影响较大, 待继续考究, 反演中对光谱进行进一步精配准?)
    Rad_test = Rad_Filepath + '\\WCO2_Radiance.csv'
    df = pds.read_table(Rad_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    trans0 = df[3]
    Rad_test = Rad_Filepath + '\\WCO2_Radiance_WL0001.csv'
    df = pds.read_table(Rad_test, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    trans1 = df[3]
    del_xco2(WF_Filepath, trans0 - trans1, 417.9823)
