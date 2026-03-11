import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_GAS
import RC_math
import RC_weight

# m_xco2 = [397.08,399.17,401.26,403.35,405.44,407.53,409.62,411.71,413.80,
#           415.89,417.98,420.07,422.16,424.25,426.34,428.43,430.52,432.61,434.70,436.79,438.88]
m_xco2 = [428.43, 426.34, 424.25, 422.16, 420.07, 417.98, 415.89, 413.80, 411.71, 409.62,407.53]


# 利用权重函数 wf_co2.dat计算 CO2吸收峰位置、左右边界
def peak_cal(wf_Filepath, peak_Filepath):
    XCO2_LEVELS = len(m_xco2)  # XCO2 能级数
    # 逐 XCO2能级输出吸收峰位置、深度、左右边界信息
    AbsorbPeak_SUM = []
    WLGAS_SUM = []
    WFGAS_SUM = []
    for xco2_i in m_xco2:
        Filepath = wf_Filepath + '\\xco%.2f\\' % xco2_i
        obj_wf = RC_weight.Weight(Filepath, 6)
        obj_gas = RC_GAS.GAS2(Filepath, True)
        df = obj_gas.ILS_Conv('WCO2', obj_wf._BandWFSum['WCO2']['co2'], 'WAVELEN', 'WF')
        wl_gas = df['WAVELEN']
        wf_gas = -df['WF']  # ILS卷积后 co2总吸收权重函数

        WLGAS_SUM.append(wl_gas.values)
        WFGAS_SUM.append(wf_gas.values)
        peak_id, peak_bool = RC_math.find_peak(wf_gas.values, 0.1, 5)  # 查找 CO2吸收峰
        slope = np.diff(wf_gas) / np.diff(wl_gas)  # co2权重函数一阶导数
        # slope2 = np.diff(np.diff(wf_gas) / np.diff(wl_gas)) / np.diff(wl_gas[:-1])  # co2权重函数二阶导数
        AbsorbPeak = []

        plt.figure(figsize=[18, 4])
        plt.plot(obj_gas.get_BandRad()['WCO2']['WAVELEN'], 1 - obj_gas.get_BandRad()['WCO2']['TRANS'], '.-',
                 linewidth=0.5,
                 markersize=4)
        plt.plot(wl_gas, wf_gas, '.-', linewidth=0.5, markersize=4)
        for idx in peak_id:
            APeak = {'ID': idx, 'WAVELEN': wl_gas[idx], 'DEPTH': wf_gas[idx]}
            IsFindBound = False
            for k in np.arange(idx, idx - 20, -1):  # 查找吸收峰左边界
                # if slope[k] < 0.4 and wf_gas[k] < 0.1 and wf_gas[k] < wf_gas[idx] / 2:
                if (slope[k] * slope[k - 1]) < 0 and wf_gas[k] < wf_gas[idx] / 2:
                    APeak['LBOUND_ID'] = k
                    APeak['LBOUND_WAVELEN'] = wl_gas[k]
                    APeak['LBOUND_DEPTH'] = wf_gas[k]
                    IsFindBound = True
                    break
                if k == idx - 19:
                    IsFindBound = False
                    print("Left boundary not found! peak_wl = {}".format(wl_gas[idx]))
            for j in np.arange(idx, idx + 20, 1):  # 查找吸收峰右边界
                if (slope[j] * slope[j + 1]) < 0 and wf_gas[j] < wf_gas[idx] / 2:
                    APeak['RBOUND_ID'] = j
                    APeak['RBOUND_WAVELEN'] = wl_gas[j]
                    APeak['RBOUND_DEPTH'] = wf_gas[j]
                    break
                if j == idx + 19:
                    IsFindBound = False
                    print("Right boundary not found! peak_wl = {}".format(wl_gas[idx]))
            if IsFindBound:
                AbsorbPeak.append(APeak)  # AbsorbPeak[peak_id]{'ID','WAVELEN','DEPTH',BOUND etc.}
                plt.plot(APeak['LBOUND_WAVELEN'], APeak['LBOUND_DEPTH'], 'rx')
                plt.plot(APeak['RBOUND_WAVELEN'], APeak['RBOUND_DEPTH'], 'b+')
                plt.axvline(APeak['WAVELEN'], linewidth=0.4)
                plt.plot(APeak['WAVELEN'], APeak['DEPTH'], 'rx')
        plt.tight_layout()
        plt.show()
        AbsorbPeak_SUM.append(AbsorbPeak)  # AbsorbPeak_SUM[xco2_i][peak_id]{'ID','WAVELEN','DEPTH',BOUND etc.}

    PEAKS_NUM = len(AbsorbPeak_SUM[0])  # 吸收峰数量
    for p in range(XCO2_LEVELS):
        # 计算左右边界内权重函数均值 AbsorbPeak_SUM[xco2_i][peak_id]['DEPTH_AVER']
        for q in range(PEAKS_NUM):
            AbsorbPeak_SUM[p][q]['DEPTH_AVER'] = np.average(
                WFGAS_SUM[p][AbsorbPeak_SUM[p][q]['LBOUND_ID']:AbsorbPeak_SUM[p][q]['RBOUND_ID']])
        # 按 XCO2能级输出 AbsorbPeak_SUM[xco2_i], './Data/CO2_Peak/AbsorbPeakXCO2_%.2f.csv' % m_xco2[xco2_id]
        AbsorbPeak_XCO2 = pds.DataFrame()
        for key in AbsorbPeak_SUM[0][0].keys():
            AbsorbPeak_XCO2[key] = np.empty(PEAKS_NUM)
        for (i, peak_i) in zip(range(PEAKS_NUM), AbsorbPeak_SUM[p]):
            for key_i in peak_i.keys():
                AbsorbPeak_XCO2[key_i][i] = peak_i[key_i]
        AbsorbPeak_XCO2.to_csv(peak_Filepath + '\\AbsorbPeakXCO2_%.2f.csv' % m_xco2[p], sep=',', header=True,
                               index=False)
        print('OUTFILE: {}\\AbsorbPeakXCO2_{:.2f}.csv'.format(peak_Filepath, m_xco2[p]))

    # 统计全部不同量级XCO2吸收峰位置, 取交集确定所有XCO2量级共有吸收峰
    PEAK_ID_ALL = []
    for xco2_j in range(XCO2_LEVELS):
        peak_num = len(AbsorbPeak_SUM[xco2_j])
        if xco2_j == 0:
            for idx in range(peak_num):
                PEAK_ID_ALL.append(AbsorbPeak_SUM[xco2_j][idx]['ID'])
        else:
            PEAK_ID_i = []
            for idx in range(peak_num):
                PEAK_ID_i.append(AbsorbPeak_SUM[xco2_j][idx]['ID'])
            PEAK_ID_ALL = list(set(PEAK_ID_ALL).intersection(set(PEAK_ID_i)))   # 取交集
    for xco2_j in range(XCO2_LEVELS):
        peak_num = len(AbsorbPeak_SUM[xco2_j])
        for idx in range(peak_num):
            if AbsorbPeak_SUM[xco2_j][idx]['ID'] not in PEAK_ID_ALL:
                print("================",m_xco2[xco2_j],"====",AbsorbPeak_SUM[xco2_j][idx]['ID'])
                del AbsorbPeak_SUM[xco2_j][idx]

    PEAKS_NUM = len(AbsorbPeak_SUM[0])  # 吸收峰数量
    # 统计所有吸收峰不同 XCO2量级左右边界,取各自众数作为统一边界 LBOUND_ID_ALL[peak_id], RBOUND_ID_ALL[peak_id]
    LBOUND_ID = []
    RBOUND_ID = []
    for xco2_j in range(XCO2_LEVELS):
        LBOUND_ID_i = []
        RBOUND_ID_i = []
        for idx in range(PEAKS_NUM):
            LBOUND_ID_i.append(AbsorbPeak_SUM[xco2_j][idx]['LBOUND_ID'])
            RBOUND_ID_i.append(AbsorbPeak_SUM[xco2_j][idx]['RBOUND_ID'])
        LBOUND_ID.append(LBOUND_ID_i)
        RBOUND_ID.append(RBOUND_ID_i)
    LBOUND_ID_ALL = np.empty(len(LBOUND_ID[0]), dtype=int)
    RBOUND_ID_ALL = np.empty(len(RBOUND_ID[0]), dtype=int)
    for k in range(len(LBOUND_ID[0])):
        LBOUND_ID_ALL[k] = np.argmax(np.bincount(np.asarray(LBOUND_ID).astype(int)[:, k]))
        RBOUND_ID_ALL[k] = np.argmax(np.bincount(np.asarray(RBOUND_ID).astype(int)[:, k]))


    # 吸收峰波长 PeakWL
    PeakWL = np.empty(PEAKS_NUM)
    for pid in range(PEAKS_NUM):
        PeakWL[pid] = AbsorbPeak_SUM[0][pid]['WAVELEN']

    # LBOUND_ID_ALL[peak_id], RBOUND_ID_ALL[peak_id] 输出为文件 './Data/CO2_Peak/AbsorbPeakXCO2_BoundID.csv'
    df_bound = pds.DataFrame({'WAVELEN': PeakWL, 'LBOUND': LBOUND_ID_ALL, 'RBOUND': RBOUND_ID_ALL})
    df_bound.to_csv(peak_Filepath + '\\AbsorbPeakXCO2_BoundID.csv', sep=',', index=False, encoding='utf-8')
    print('OUTFILE: {}\\AbsorbPeakXCO2_BoundID.csv'.format(peak_Filepath))


# 利用peak_cal()计算所得CO2吸收峰位置, 计算吸收峰位置处平均透过率
def depth_cal(int_Filepath, peak_Filepath):
    XCO2_LEVELS = len(m_xco2)  # XCO2 能级数
    # 逐 XCO2能级获取透过率数据
    WL_SUM = []
    TRANS_SUM = []
    Filepath = int_Filepath + '\\xco0.00\\'
    obj_gas = RC_GAS.GAS2(Filepath, True)
    wl_gas = obj_gas.get_BandRad()['WCO2']['WAVELEN']
    trans_gas0 = obj_gas.get_BandRad()['WCO2']['TRANS'] - 1
    plt.figure()
    plt.plot(wl_gas, trans_gas0)
    for xco2_i in m_xco2:
        Filepath = int_Filepath + '\\xco%.2f\\' % xco2_i
        obj_gas = RC_GAS.GAS2(Filepath, True)
        wl_gas = obj_gas.get_BandRad()['WCO2']['WAVELEN']
        trans_gas = obj_gas.get_BandRad()['WCO2']['TRANS'] - trans_gas0
        plt.figure()
        plt.plot(wl_gas, trans_gas)
        for i in range(len(trans_gas)):
            trans_gas[i] = -(trans_gas[i] - 1)
        plt.figure()
        plt.plot(wl_gas, trans_gas)
        plt.show()
        WL_SUM.append(wl_gas.values)
        TRANS_SUM.append(trans_gas.values)

    # 利用权重函数计算所得CO2吸收峰位置
    df_bound = pds.read_table(peak_Filepath + '/AbsorbPeakXCO2_BoundID.csv', sep=',', header=0)
    df_wl = df_bound['WAVELEN'].values
    df_LBOUND = df_bound['LBOUND'].values
    df_RBOUND = df_bound['RBOUND'].values
    PEAK_NUM = len(df_wl)
    AbsorbPeak_SUM = np.zeros(shape=[XCO2_LEVELS, PEAK_NUM])
    for p in range(XCO2_LEVELS):
        # CO2权重函数所得吸收峰位置及边界, 计算左右边界内权重函数均值 AbsorbPeak_SUM[xco2_i][peak_id]['DEPTH_AVER']
        for q in range(PEAK_NUM):
            AbsorbPeak_SUM[p][q] = np.average(TRANS_SUM[p][df_LBOUND[q]:df_RBOUND[q]])

    # AbsorbPeak_SUM[xco2_i][peak_id] 输出为文件 './Data/CO2_Peak/AbsorbPeakXCO2_DepthSum.csv'
    DepthSum = []
    for xco2_j in range(XCO2_LEVELS):
        DepthSum_i = []
        for idx in range(PEAK_NUM):
            DepthSum_i.append(AbsorbPeak_SUM[xco2_j][idx])
        DepthSum.append(DepthSum_i)
    df_depth = pds.DataFrame(columns=m_xco2, index=df_wl, data=np.asarray(DepthSum).transpose())
    df_depth.to_csv(peak_Filepath + '\\AbsorbPeakXCO2_DepthSum.csv', sep=',', encoding='utf-8')
    print('OUTFILE: {}\\AbsorbPeakXCO2_DepthSum.csv'.format(peak_Filepath))


# 拟合各吸收峰处平均透过率与 XCO2, 计算线性系数
def coef_cal(peak_Filepath):
    df = pds.read_table(peak_Filepath + '\\AbsorbPeakXCO2_DepthSum.csv', sep=',', index_col=0, header=0,
                        encoding='utf-8')
    xco2_all = df.columns.astype(np.float64)
    coeff = []
    for i in range(len(df.index)):
        depth_i = np.zeros(len(xco2_all))
        for (j, xco2) in zip(range(len(xco2_all)), xco2_all):
            depth_i[j] = df.values[i][j]

        z = np.polyfit(xco2_all, depth_i, 1)
        f = np.poly1d(z)
        lcor = RC_math.linecor_cal(xco2_all, depth_i)
        MAPE = RC_math.MAPE_cal(depth_i, f(xco2_all))
        z = np.append(z, [lcor, MAPE * 100])
        coeff.append(z)
        print(z, RC_math.LSM(xco2_all, depth_i))
        x = np.linspace(xco2_all[0], xco2_all[-1], 100)
        # plt.figure()
        # plt.plot(xco2_all, depth_i, 'x')
        # plt.plot(x, f(x))
        # plt.title(df.index[i])
        # plt.show()

    depth_sum = np.zeros(len(xco2_all))
    for j in range(len(xco2_all)):
        depth_sum[j] = np.sum(df.values[:, j])
    z_s = np.polyfit(xco2_all, depth_sum, 1)  # 对各吸收峰吸收权重先取和再线性拟合所得k_s,等于各吸收峰单独拟合k再求和
    f = np.poly1d(z_s)
    lcor_s = RC_math.linecor_cal(xco2_all, depth_sum)
    MAPE_s = RC_math.MAPE_cal(depth_sum, f(xco2_all))
    z_s = np.append(z_s, [lcor_s, MAPE_s])
    print(z_s, RC_math.LSM(xco2_all, depth_sum))
    # x = np.linspace(xco2_all[0], xco2_all[-1], 100)
    # plt.figure()
    # plt.plot(xco2_all, depth_sum, 'x')
    # plt.plot(x, f(x))
    # plt.show()

    for i in range(len(df.index)):
        coeff[i] = np.append(coeff[i], coeff[i][0] / z_s[1])  # 各吸收峰吸收权重占总吸收权重比重
    w_sum = np.sum(np.asarray(coeff)[:, 4])
    for i in range(len(df.index)):  # 吸收比重归一化
        coeff[i] = np.append(coeff[i], coeff[i][4] / w_sum)

    df_coef = pds.DataFrame(columns=['k', 'b', 'r', 'MAPE/%', 'w', 'Nor_w'], index=df.index, data=np.asarray(coeff))
    df_coef.to_csv(peak_Filepath + '\\AbsorbPeakXCO2_Coef.csv', sep=',', encoding='utf-8')
    print('OUTFILE: {}\\AbsorbPeakXCO2_Coef.csv'.format(peak_Filepath))


def plt_peak(int_Filepath, peak_Filepath):
    for xco2_i in m_xco2:
        wf_fp = int_Filepath + '\\xco%.2f\\' % xco2_i
        obj_gas = RC_GAS.GAS2(wf_fp, True)
        wl_gas = obj_gas.get_BandRad()['WCO2']['WAVELEN']
        trans_gas = obj_gas.get_BandRad()['WCO2']['TRANS']
        for i in range(len(trans_gas)):
            trans_gas[i] = -(trans_gas[i] - 1)
        # 采用权重函数计算所得co2吸收峰位置、左右边界
        peak_fp = peak_Filepath + '/AbsorbPeakXCO2_%.2f.csv' % xco2_i
        peak_df = pds.read_table(peak_fp, sep=',', header=0, encoding='utf-8')
        bound_fp = peak_Filepath + '/AbsorbPeakXCO2_BoundID.csv'
        bound_df = pds.read_table(bound_fp, sep=',', header=0, encoding='utf-8')
        plt.figure(figsize=[10, 6])
        # plt.plot(wl_gas, trans_gas, '.-', linewidth=0.5, markersize=4)
        # plt.plot(wl_gas[peak_df['ID'].values], trans_gas[peak_df['ID'].values], 'rx', markersize=10)
        # plt.plot(wl_gas[peak_df['RBOUND_ID'].values], trans_gas[peak_df['RBOUND_ID'].values], 'ko', markersize=6)
        # plt.plot(wl_gas[peak_df['LBOUND_ID'].values], trans_gas[peak_df['LBOUND_ID'].values], 'ko', markersize=6)
        # plt.plot(wl_gas[bound_df['LBOUND'].values], trans_gas[bound_df['LBOUND'].values], 'r+', markersize=10)
        # plt.plot(wl_gas[bound_df['RBOUND'].values], trans_gas[bound_df['RBOUND'].values], 'mx', markersize=10)
        plt.plot(trans_gas, '.-', linewidth=0.5, markersize=4)
        plt.plot(peak_df['ID'].values, trans_gas[peak_df['ID'].values], 'rx', markersize=10)
        plt.plot(peak_df['RBOUND_ID'].values, trans_gas[peak_df['RBOUND_ID'].values], 'ko', markersize=6)
        plt.plot(peak_df['LBOUND_ID'].values, trans_gas[peak_df['LBOUND_ID'].values], 'ko', markersize=6)
        plt.plot(bound_df['LBOUND'].values, trans_gas[bound_df['LBOUND'].values], 'r+', markersize=10)
        plt.plot(bound_df['RBOUND'].values, trans_gas[bound_df['RBOUND'].values], 'mx', markersize=10)
        plt.title('xco2:{}, peak_num:{}'.format(xco2_i, len(peak_df['ID'])))
        plt.show()


def del_xco2(peak_Filepath, diff_rad):
    boundfp = peak_Filepath + '\\AbsorbPeakXCO2_BoundID.csv'
    bound = pds.read_table(boundfp, sep=',', skiprows=0, header=0, encoding='utf-8')
    lb = bound['LBOUND']
    rb = bound['RBOUND']
    # 计算全部吸收峰位置处, 输入差值辐亮度光谱均值
    y_diff = []
    for i in range(len(bound)):
        y_diff.append(np.average(diff_rad[lb[i]:rb[i]]))
    print(y_diff)
    # 根据各吸收峰归一化权重, 计算差值XCO2
    coeffp = PEAK_fp + '\\AbsorbPeakXCO2_Coef.csv'
    coef = pds.read_table(coeffp, sep=',', skiprows=0, header=0, encoding='utf-8')
    k = coef['k']
    b = coef['b']
    Nor_w = coef['Nor_w']
    xco2_diff = []
    for i in range(len(bound)):
        xco2_diff_i = (y_diff[i]) / k[i]
        xco2_diff.append(xco2_diff_i)
    print(xco2_diff)
    xco2Del = np.sum(np.asarray(xco2_diff) * Nor_w)
    print(xco2Del)
    return xco2Del


if __name__ == '__main__':
    WF_fp = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\RC_WF_test1'
    PEAK_fp = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\RC_WF_test1'
    peak_cal(WF_fp, PEAK_fp)
    # depth_cal(WF_fp, PEAK_fp)
    # coef_cal(PEAK_fp)
    # plt_peak(WF_fp, PEAK_fp)

    # xco0fp = WF_fp+'\\xco401.26\WCO2_Radiance.csv'
    # df0 = pds.read_table(xco0fp, sep=',', skiprows=1, header=None, encoding='utf-8').values.transpose()
    # wl = df0[0]
    # trans0 = df0[3]
    # xco1fp = WF_fp+'\\xco401.26\WCO2_NoiseRadiance.csv'
    # df1 = pds.read_table(xco1fp, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # trans1 = df1[3]
    # diff = abs(trans1 - trans0)
    # plt.figure()
    # plt.plot(trans0/340,'.-',linewidth=0.6,markersize=5)
    # # plt.plot(trans1,'.-',linewidth=0.6,markersize=5)
    # plt.figure()
    # plt.plot(diff,'.-',linewidth=0.6)
    # # plt.show()
    # del_xco2(PEAK_fp, trans0/500)
    #
    # xco0fp = WF_fp+'\\xco401.26\WCO2_Radiance.csv'
    # df0 = pds.read_table(xco0fp, sep=',', skiprows=1, header=None, encoding='utf-8').values.transpose()
    # wl = df0[0]
    # trans0 = df0[3]
    # xco1fp = WF_fp+'\\xco399.17\WCO2_Radiance.csv'
    # df1 = pds.read_table(xco1fp, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()
    # trans1 = df1[3]
    # diff = abs(trans1 - trans0)
    # plt.figure()
    # plt.plot(trans1,'.-',linewidth=0.6)
    # plt.figure()
    # plt.plot(diff,'.-',linewidth=0.6)
    #
    # del_xco2(PEAK_fp, diff)
    # plt.show()
