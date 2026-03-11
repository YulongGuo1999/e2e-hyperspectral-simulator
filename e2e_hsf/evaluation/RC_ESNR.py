import math
import os.path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
import RC_GAS
import RC_define
import RC_fitShift

CarbonRegion = RC_define.CarbonRegionT
RegionType = RC_define.RegionType
RootPath = RC_define.RootPath


def SNR_ESNR(_RootPath_t, _ESNR):
    SNR_Filepath = _RootPath_t + 'SNR\\ILSn_3.14\\B2_SNR.csv'
    _SNR = pds.read_table(SNR_Filepath, sep=',', skiprows=0, header=0).values.transpose()[1]
    _SNR_total = []
    for i in range(len(_SNR)):
        # snr_t = (_SNR[i] * _ESNR[i]) / (_SNR[i] + _ESNR[i])
        snr_t = 1/math.sqrt((1/_SNR[i])**2+(1/_ESNR[i])**2)
        _SNR_total.append(snr_t)
    return _SNR, _SNR_total


# 暗背景系统偏移
def DarkOffset_ESNR(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    # 不同暗背景系统偏移水平
    ESNR = pds.DataFrame()
    FilePath_t = []
    DarkOffset_level = [0.000 + 0.001 * i for i in np.arange(-10, 11)]
    for darkoff in DarkOffset_level:
        filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\DarkDNOffset{:.3f}\\'.format(darkoff)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_CorRadiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        # plt.figure()
        # plt.plot(TransGas_True_OFF)
        # plt.plot(TransGas_True_Rad)
        # plt.figure()
        # plt.plot(TransGas_True_OFF - TransGas_True_Rad)
        # plt.show()
        ESNR['DarkOffset%.4f' % darkoff] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 一阶辐射定标增益系数偏移
def Gain1Offset_ESNR(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    # 不同阶辐射定标增益系数偏移水平
    ESNR = pds.DataFrame()
    FilePath_t = []
    Gain1_OffsetLevel = [0.000 + 0.005 * i for i in np.arange(-14, 16, 2)]
    for gain1off in Gain1_OffsetLevel:
        filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\Gain1Offset{:.3f}\\'.format(gain1off)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_CorRadiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)

        ESNR['Gain1Offset%.3f' % gain1off] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 辐射定标偏置偏移
def OffsetOffset_ESNR(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    # 不同辐射定标偏置偏移水平
    ESNR = pds.DataFrame()
    FilePath_t = []
    # Offset_OffsetLevel = [0.00 + 0.05 * i for i in np.arange(-10, 11)]
    Offset_OffsetLevel = [0.00 + 0.1 * i for i in np.arange(-8, 9, 1)]
    for offsetoff in Offset_OffsetLevel:
        filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\OffsetOffset{:.3f}\\'.format(offsetoff)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_CorRadiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)

        ESNR['OffsetOffset%.3f' % offsetoff] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# ILS超高斯阶次
def ILSn_ESNR(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()
    FilePath_t = []
    ILSn = [3.14 + 0.04 * i for i in np.arange(-10, 11)]
    for ilsn in ILSn:
        if ilsn == 2.5:
            continue
        filepath_t = _RootPath_t + 'Radiance\\ILSn_{:.2f}\\Normal_0.00000\\'.format(ilsn)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_Radiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        ESNR['ILSn_%.3f' % ilsn] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# ILS顶部凹陷/底部凸起不规则性
def ILSirr_ESNR(_RootPath_t, irr_type='TopDepress'):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]

    path = os.walk(_RootPath_t + 'Radiance\\ILSn_3.14')
    DiffIndex = []
    for path_lst, dir_lst, file_lst in path:
        for dir_name in dir_lst:
            if dir_name.split('_')[0] == irr_type:
                DiffIndex.append(float(dir_name.split('_')[1]))
    ESNR = pds.DataFrame()
    FilePath_t = []
    for diffindex in DiffIndex:
        filepath_t = _RootPath_t + 'Radiance\\ILSn_3.14\\{}_{:.5f}\\'.format(irr_type, diffindex)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_Radiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        ESNR['Diffindex%.5f' % diffindex] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 非线性校正误差
def Nonlinear_ESNR(_RootPath_t):
    Gain2 = [0.1 * i/2 for i in np.arange(-10, 11, 1)]
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()
    FilePath_t = []
    for gain2 in Gain2:
        filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\Nonlinear{:.2f}E-11\\'.format(gain2)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_CorRadiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        ESNR['Nonlinear%.2fE-11' % gain2] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 通道间相对辐射校正误差
def RelCal_ESNR(_RootPath_t):
    RelCal_OffsetLevel = [0.000 + 0.0002 * i for i in np.arange(1, 16)]
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()
    FilePath_t = []
    for relcaloff in RelCal_OffsetLevel:
        filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\RelCal{:.4f}\\'.format(relcaloff)
        if not os.path.exists(filepath_t):
            os.mkdir(filepath_t)
        ESNR['RelCal%.4f' % relcaloff] = np.full(len(WLGas_True_OFF),1/relcaloff)
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 波长偏移误差 (若不考虑反演过程中的波长修正, 产生的观测误差为波长偏移前后光谱直接相减)
def WLOffset_ESNR(_RootPath_t):
    WLOffset = [0.002 * i for i in np.arange(-8, 9)]
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()
    FilePath_t = []
    for wl_offset in WLOffset:
        if wl_offset == 0:
            continue
        filepath_t = _RootPath_t + 'Radiance\\ILSn_3.14\\WLOffset{:.4f}\\'.format(wl_offset)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_Radiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]

        # 进行光谱精配准后再计算残差谱
        DelTrans = abs(RC_fitShift.spec_fitted(WLGas_True_OFF, TransGas_True_Rad, TransGas_True_OFF, -wl_offset))
        # DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        ESNR['WLOffset%.4f' % wl_offset] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 光谱分辨率展宽
def ResOffset_ESNR(_RootPath_t):
    ResOffset = [0.001 * i for i in np.arange(-5, 16)]
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()
    FilePath_t = []
    for res_offset in ResOffset:
        if res_offset == 0:
            continue
        filepath_t = _RootPath_t + 'Radiance\\ILSn_3.14\\ResOffset{:.3f}\\'.format(res_offset)
        TransGas_True_OFF = \
            pds.read_table(filepath_t + 'B2_Radiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]
        DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
        ESNR['ResOffset%.3f' % res_offset] = TransGas_True_Rad / DelTrans
        FilePath_t.append(filepath_t)
    return FilePath_t, WLGas_True_OFF, ESNR


# 各辐射定标不确定度综合误差
def All_ESNR(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_2.50\\Normal_0.00000\\B2_Radiance.csv'
    TransGas_True_Rad = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[5]
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]
    ESNR = pds.DataFrame()

    Gain1Offset_level = RC_define.Sync_Gain1Offset_level    # 绝对辐射定标精度
    Offset_OffsetLevel = RC_define.Sync_Offset_OffsetLevel   # 正向影响CorRad
    DarkOffset_level = RC_define.Sync_DarkOffset_level    # 正向影响CorRad
    Gain2 = RC_define.Sync_Gain2        # 负向影响CorRad
    RelCal_OffsetLevel = RC_define.Sync_RelCal_OffsetLevel  # 通道间相对辐射定标精度

    FilePath_t = []
    filepath_t = _RootPath_t + 'CorRadiance\\ILSn_2.50\\All_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}\\'.\
        format(Gain1Offset_level, Offset_OffsetLevel, Gain2 * 1e11, DarkOffset_level, RelCal_OffsetLevel)
    TransGas_True_OFF = pds.read_table(filepath_t + 'B2_CorRadiance.csv', sep=',', skiprows=0, header=0).values.transpose()[5]

    DelTrans = abs(TransGas_True_OFF - TransGas_True_Rad)
    ESNR_t = TransGas_True_Rad / DelTrans
    for i in range(len(ESNR_t)):
        esnr_t = 1/math.sqrt((1/ESNR_t[i])**2 + RelCal_OffsetLevel**2)
        ESNR_t[i] = esnr_t
    ESNR['syn'] = ESNR_t
    FilePath_t.append(filepath_t)

    return FilePath_t, WLGas_True_OFF, ESNR


# 各辐射定标不确定度综合误差
def All_ESNR_2(_RootPath_t):
    TransFP_True_Rad = _RootPath_t + 'Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'
    WLGas_True_OFF = \
        pds.read_table(TransFP_True_Rad, sep=',', skiprows=0, header=0).values.transpose()[0]

    Gain1Offset_level = RC_define.Sync_Gain1Offset_level    # 绝对辐射定标精度
    Offset_OffsetLevel = RC_define.Sync_Offset_OffsetLevel   # 正向影响CorRad
    DarkOffset_level = RC_define.Sync_DarkOffset_level    # 正向影响CorRad
    Gain2 = RC_define.Sync_Gain2        # 负向影响CorRad
    RelCal_OffsetLevel = RC_define.Sync_RelCal_OffsetLevel  # 通道间相对辐射定标精度

    Gain1Offset_esnr_fp = _RootPath_t + 'CorRadiance\\ILSn_3.14\\Gain1Offset{:.3f}\\B2_ESNR.csv'.format(Gain1Offset_level)
    OffsetOffset_esnr_fp = _RootPath_t + 'CorRadiance\\ILSn_3.14\\OffsetOffset{:.3f}\\B2_ESNR.csv'.format(Offset_OffsetLevel)
    DarkOffset_esnr_fp = _RootPath_t + 'CorRadiance\\ILSn_3.14\\DarkDNOffset{:.3f}\\B2_ESNR.csv'.format(DarkOffset_level)
    Gain2Offset_esnr_fp = _RootPath_t + 'CorRadiance\\ILSn_3.14\\Nonlinear{:.2f}E-11\\B2_ESNR.csv'.format(Gain2*1e11)

    Gain1Offset_esnr = pds.read_table(Gain1Offset_esnr_fp, sep=',', skiprows=0, header=0).values.transpose()[2]
    OffsetOffset_esnr = pds.read_table(OffsetOffset_esnr_fp, sep=',', skiprows=0, header=0).values.transpose()[2]
    DarkOffset_esnr = pds.read_table(DarkOffset_esnr_fp, sep=',', skiprows=0, header=0).values.transpose()[2]
    Gain2Offset_esnr = pds.read_table(Gain2Offset_esnr_fp, sep=',', skiprows=0, header=0).values.transpose()[2]
    RelCal_esnr = 1/RelCal_OffsetLevel

    ESNR = pds.DataFrame()
    FilePath_t = []
    filepath_t = _RootPath_t + 'CorRadiance\\ILSn_3.14\\All_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}\\'.\
        format(Gain1Offset_level, Offset_OffsetLevel, Gain2 * 1e11, DarkOffset_level, RelCal_OffsetLevel)

    ESNR_t = np.zeros(len(Gain1Offset_esnr))
    for i in range(len(Gain1Offset_esnr)):
        ESNR_t[i] = 1/math.sqrt((1/Gain1Offset_esnr[i])**2 + (1/OffsetOffset_esnr[i])**2 +
                             (1/DarkOffset_esnr[i])**2 + (1/Gain2Offset_esnr[i])**2 + (1/RelCal_esnr)**2)
    ESNR['syn'] = ESNR_t
    FilePath_t.append(filepath_t)

    return FilePath_t, WLGas_True_OFF, ESNR


def ESNR_main(m_offset_type):
    SZA_l = [10, 20, 30, 40, 50, 60, 70, 80]
    Albedo_l = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    for m_SZA in SZA_l:
        for m_Albedo in Albedo_l:
            RC_define.SZA = m_SZA / 180 * RC_define.PI
            RC_define.Albedo = m_Albedo

            m_RootPath = RootPath + 'XCO{}\\SZA{}_Albedo{}\\'.format(
                RC_define.CarbonRegionT[RC_define.RegionType]['TXCO2']
                , m_SZA, m_Albedo)
            if m_offset_type == 0:
                m_filepath_t, m_WL, m_ESNR = DarkOffset_ESNR(m_RootPath)
            elif m_offset_type == 4:
                m_filepath_t, m_WL, m_ESNR = ILSn_ESNR(m_RootPath)
            elif m_offset_type == 5:
                m_filepath_t, m_WL, m_ESNR = ILSirr_ESNR(m_RootPath, 'BottomBulge')     # BottomBulge,TopDepress
            elif m_offset_type == 6:
                m_filepath_t, m_WL, m_ESNR = ILSirr_ESNR(m_RootPath, 'TopDepress')     # BottomBulge,TopDepress
            elif m_offset_type == 1:
                m_filepath_t, m_WL, m_ESNR = Nonlinear_ESNR(m_RootPath)
            elif m_offset_type == 3:
                m_filepath_t, m_WL, m_ESNR = Gain1Offset_ESNR(m_RootPath)
            elif m_offset_type == 2:
                m_filepath_t, m_WL, m_ESNR = OffsetOffset_ESNR(m_RootPath)
            elif m_offset_type == 7:
                m_filepath_t, m_WL, m_ESNR = RelCal_ESNR(m_RootPath)
            elif m_offset_type == 8:
                m_filepath_t, m_WL, m_ESNR = WLOffset_ESNR(m_RootPath)
            elif m_offset_type == 9:
                m_filepath_t, m_WL, m_ESNR = ResOffset_ESNR(m_RootPath)
            else:
                m_filepath_t, m_WL, m_ESNR = All_ESNR_2(m_RootPath)
            for (key_value, i) in zip(m_ESNR.columns, range(len(m_filepath_t))):
                SNR, SNR_total = SNR_ESNR(m_RootPath, m_ESNR[key_value])
                out_ESNR = pds.DataFrame()
                out_ESNR['WAVELEN'] = m_WL
                out_ESNR['SNR'] = SNR
                out_ESNR['ESNR'] = m_ESNR[key_value]
                out_ESNR['SNRTotal'] = SNR_total
                _header = ['WAVELEN[nm]', 'SNR', 'ESNR', 'SNRTotal']
                if not os.path.exists(m_filepath_t[i]):
                    os.mkdir(m_filepath_t[i])
                out_ESNR.to_csv(m_filepath_t[i] + 'B2_ESNR.csv', sep=',', header=_header, index=False)
                print('OutFile:{}'.format(m_filepath_t[i] + 'B2_ESNR.csv'))

                fig, axes = plt.subplots(2, 2, figsize=(10, 8))
                fig.suptitle('{}\nESNR: Mean({:.1f}), Min({:.1f})\nSNR_Total: Mean({:.1f}), Min({:.1f})'
                             .format(key_value, np.mean(m_ESNR[key_value].values), np.min(m_ESNR[key_value].values),
                                     np.mean(SNR_total), np.min(SNR_total)))
                axes[0, 0].set_title('ESNR')
                axes[0, 0].plot(m_ESNR[key_value], 'b.-', linewidth=0.5, markersize=2)
                axes[0, 1].set_title('ESNR (340~1E4)')
                axes[0, 1].plot(m_ESNR[key_value], 'b.-', linewidth=0.5, markersize=2)
                axes[0, 1].set_ylim(0, 1e4)
                axes[0, 1].axhline(340, linestyle='--', color='r', linewidth=0.4)
                axes[1, 0].set_title('SNR_total')
                axes[1, 0].plot(SNR_total, 'r.-', linewidth=0.5, markersize=2)
                axes[1, 1].set_title('SNR && SNR_total')
                axes[1, 1].plot(SNR_total, 'r-', linewidth=0.3, markersize=2, label='SNR_total')
                axes[1, 1].plot(SNR, 'b.-', linewidth=0.3, markersize=2, label='SNR')
                plt.legend()
                plt.savefig(m_filepath_t[i] + 'B2_ESNR.png')
                plt.close('all')
                # plt.show()


if __name__ == '__main__':
    ESNR_main(9)
