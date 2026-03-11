import re
import math
import matplotlib.pyplot as plt
import numpy as np
import RC_define
import RC_figure
import os
import pandas as pds
import RC_gain2

# Source:碳源, Sink:碳汇, Neutral:碳中性
CarbonRegion = RC_define.CarbonRegionT
RegionType = RC_define.RegionType
RootPath = RC_define.RootPath


def offset_XCO2Error(RootPath_t, type):
    """
    Args:
        RootPath_t: 输入数据文件夹(指定SZA、Albedo)
        type: 不确定度类型
    Returns:
        change_index (list): 定标不确定度变化范围
        SNR_aver (float): 信噪比曲线均值
        ESNR_Aver_l (list): 各定标不确定度等级产生的等效信噪比曲线均值
        TSNR_Aver_l (list): 各定标不确定度等级产生的综合信噪比曲线均值(信噪比&&等效信噪比)
        SNR_XCO2_Error (float): 不考虑定标不确定度下的XCO2探测精度误差(仅由信噪比影响)
        SNR_XCO2_Error30 (float): 不考虑定标不确定度下的XCO2探测精度误差(考虑CO2吸收线数量30)
        XCO2_Error_l (list): 各定标不确定度等级下的XCO2探测精度误差
    """
    main_SNR_FilePath = RootPath_t + 'SNR\\ILSn_3.14\\'
    XCO2_Result_FP = main_SNR_FilePath + 'LSP_Result_1.csv'
    # XCO2_Result30_FP = main_SNR_FilePath + 'LSP_Result_30.csv'
    SNR_Result_FP = main_SNR_FilePath + 'B2_SNR.csv'
    SNR = pds.read_table(SNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[1]
    SNR_aver = np.average(SNR)
    with open(XCO2_Result_FP, 'r+') as csvfile:
        lines = csvfile.readlines()
        for line in lines:
            if 'XCO2_Error:' in line:
                SNR_XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
    # with open(XCO2_Result30_FP, 'r+') as csvfile:
    #     lines = csvfile.readlines()
    #     for line in lines:
    #         if 'XCO2_Error:' in line:
    #             SNR_XCO2_Error30 = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))

    Sync_XCO2_Error = 0
    if type == -2:
        main_SyncXCO2_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\All_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}\\'.format(
            RC_define.Sync_Gain1Offset_level,
            RC_define.Sync_Offset_OffsetLevel,
            RC_define.Sync_Gain2 * 1e11,
            RC_define.Sync_DarkOffset_level,
            RC_define.Sync_RelCal_OffsetLevel
        )
        SyncXCO2_Result_FP = main_SyncXCO2_FilePath + 'LSP_Result_1.csv'
        with open(SyncXCO2_Result_FP, 'r+') as csvfile:
            lines = csvfile.readlines()
            for line in lines:
                if 'XCO2_Error:' in line:
                    Sync_XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))

    change_index = []
    XCO2_Error_l = []
    ESNR_Aver_l = []
    TSNR_Aver_l = []
    # 一阶辐射定标增益偏移
    if type == 0:
        Gain1_OffsetLevel = [0.000 + 0.005 * i for i in np.arange(-14, 16, 2)]
        change_index = [format(num, '.3f') for num in Gain1_OffsetLevel]
        for gain1off in Gain1_OffsetLevel:
            main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\Gain1Offset{:.3f}\\'.format(gain1off)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # 辐射定标偏置偏移
    elif type == 1:
        Offset_OffsetLevel =[0.00 + 0.1 * i for i in np.arange(-8, 9, 1)]
        change_index = [format(num, '.3f') for num in Offset_OffsetLevel]
        for offset in Offset_OffsetLevel:
            main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\OffsetOffset{:.3f}\\'.format(offset)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # 非线性度测量偏移
    elif type == 2:
        Gain2 = [0.1 * i/2 for i in np.arange(-10, 11, 1)]
        # change_index = [format(num, '.2f') for num in Gain2]
        change_index = []
        for _gain2 in Gain2:
            INL = RC_gain2.Gain2_to_INLE(_gain2 * 1e-11)[0]
            change_index.append(format(INL * np.sign(_gain2), '.5f'))

        for gain2 in Gain2:
            main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\Nonlinear{:.2f}E-11\\'.format(gain2)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # 暗背景测量偏移
    elif type == 3:
        DarkOffset_level = [0.000 + 0.001 * i for i in np.arange(-10, 11)]
        change_index = [format(num, '.3f') for num in DarkOffset_level]
        for darkoff in DarkOffset_level:
            main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\DarkDNOffset{:.3f}\\'.format(darkoff)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # 通道间相对辐射定标不确定度
    elif type == 4:
        RelCal_OffsetLevel = [0.000 + 0.0002 * i for i in np.arange(1, 16)]
        change_index = [format(num, '.4f') for num in RelCal_OffsetLevel]
        for relcaloff in RelCal_OffsetLevel:
            main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\RelCal{:.4f}\\'.format(relcaloff)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # ILS超高斯阶次偏移
    elif type == 5:
        ILSn = [3.14 + 0.04 * i for i in np.arange(-10, 11)]
        change_index = [format(num, '.2f') for num in ILSn]
        for ilsn in ILSn:
            if ilsn == 3.14:
                XCO2_Error_l.append(SNR_XCO2_Error)
                ESNR_Aver_l.append(1e-9)
                TSNR_Aver_l.append(1/SNR_aver)
                continue
            else:
                main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_{:.2f}\\Normal_0.00000\\'.format(ilsn)
                ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
                ESNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        2]
                ESNR_Aver_l.append(np.average(1 / ESNR))
                TSNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        3]
                TSNR_Aver_l.append(np.average(1 / TSNR))
                XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
                with open(XCO2_Result_FP, 'r+') as csvfile:
                    lines = csvfile.readlines()
                    for line in lines:
                        if 'XCO2_Error:' in line:
                            XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                            XCO2_Error_l.append(XCO2_Error)

    # ILS不规则性 BottomBulge
    elif type == 6:
        path = os.walk(RootPath_t + 'Radiance\\ILSn_3.14')
        DiffIndex = []
        for path_lst, dir_lst, file_lst in path:
            for dir_name in dir_lst:
                if dir_name.split('_')[0] == 'BottomBulge':
                    DiffIndex.append(float(dir_name.split('_')[1]))
        change_index = [format(num, '.7f') for num in DiffIndex]
        for diffindex in DiffIndex:
            main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\{}_{:.5f}\\'.format('BottomBulge', diffindex)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # ILS不规则性 TopDepress
    elif type == 7:
        path = os.walk(RootPath_t + 'Radiance\\ILSn_3.14')
        DiffIndex = []
        for path_lst, dir_lst, file_lst in path:
            for dir_name in dir_lst:
                if dir_name.split('_')[0] == 'TopDepress':
                    DiffIndex.append(float(dir_name.split('_')[1]))
        change_index = [format(num, '.7f') for num in DiffIndex]
        for diffindex in DiffIndex:
            main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\{}_{:.5f}\\'.format('TopDepress', diffindex)
            ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
            ESNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
            ESNR_Aver_l.append(np.average(1 / ESNR))
            TSNR = pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
            TSNR_Aver_l.append(np.average(1 / TSNR))
            XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
            with open(XCO2_Result_FP, 'r+') as csvfile:
                lines = csvfile.readlines()
                for line in lines:
                    if 'XCO2_Error:' in line:
                        XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                        XCO2_Error_l.append(XCO2_Error)

    # 中心波长偏移
    elif type == 8:
        WLOffset = [0.002 * i for i in np.arange(-8, 9)]
        change_index = [format(num, '.3f') for num in WLOffset]
        for wl_offset in WLOffset:
            if wl_offset == 0:
                XCO2_Error_l.append(SNR_XCO2_Error)
                ESNR_Aver_l.append(1e-9)
                TSNR_Aver_l.append(1/SNR_aver)
                continue
            else:
                main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\WLoffset{:.4f}\\'.format(wl_offset)
                ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
                ESNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        2]
                ESNR_Aver_l.append(np.average(1 / ESNR))
                TSNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        3]
                TSNR_Aver_l.append(np.average(1 / TSNR))
                XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
                with open(XCO2_Result_FP, 'r+') as csvfile:
                    lines = csvfile.readlines()
                    for line in lines:
                        if 'XCO2_Error:' in line:
                            XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                            XCO2_Error_l.append(XCO2_Error)

    # 光谱分辨率展宽
    elif type == 9:
        ResOffset = [0.001 * i for i in np.arange(-5, 16)]
        change_index = [format(num, '.3f') for num in ResOffset]
        for res_offset in ResOffset:
            if res_offset == 0:
                XCO2_Error_l.append(SNR_XCO2_Error)
                ESNR_Aver_l.append(1e-9)
                TSNR_Aver_l.append(1/SNR_aver)
                continue
            else:
                main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\Resoffset{:.3f}\\'.format(res_offset)
                ESNR_Result_FP = main_ESNR_FilePath + 'B2_ESNR.csv'
                ESNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        2]
                ESNR_Aver_l.append(np.average(1 / ESNR))
                TSNR = \
                    pds.read_table(ESNR_Result_FP, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[
                        3]
                TSNR_Aver_l.append(np.average(1 / TSNR))
                XCO2_Result_FP = main_ESNR_FilePath + 'LSP_Result_1.csv'
                with open(XCO2_Result_FP, 'r+') as csvfile:
                    lines = csvfile.readlines()
                    for line in lines:
                        if 'XCO2_Error:' in line:
                            XCO2_Error = float(str(re.findall(r'XCO2_Error:(.*?)\n', line)[0]))
                            XCO2_Error_l.append(XCO2_Error)

    print('SNR_XCO2_Error:%f' % SNR_XCO2_Error)
    # print('SNR_XCO2_Error30:%f' % SNR_XCO2_Error30)
    print('SNR_Aver:%f' % SNR_aver)
    print('Sync_XCO2_Error:%f' % Sync_XCO2_Error)
    print('change_index:{}\nESNR_Aver:{}\nTSNR_Aver:{}\nXCO2_Error:{}\n'.format(change_index, ESNR_Aver_l, TSNR_Aver_l,
                                                                                XCO2_Error_l))
    return [change_index, SNR_aver, ESNR_Aver_l, TSNR_Aver_l, SNR_XCO2_Error, 0, Sync_XCO2_Error,
            XCO2_Error_l]


def out_XCO2Error(_Type):
    _SZA_l = [10, 20, 30, 40, 50, 60, 70, 80]
    _Albedo_l = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    _SNR_Aver = []
    _ESNR_Aver = []
    _TSNR_Aver = []
    _SNR_XCO2_Error = []
    _SNR_XCO2_Error30 = []
    _Sync_XCO2_Error = []
    _XCO2_Error_equ = []
    _XCO2_RelError_equ = []
    _XCO2_RelError_sub = []
    _label = []
    for (_SZA, i) in zip(_SZA_l, range(len(_SZA_l))):
        for (_Albedo, j) in zip(_Albedo_l, range(len(_Albedo_l))):
            print('SZA{}_Albedo{}'.format(_SZA, _Albedo))
            RootPath = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\SZA_Albedo_final\\{}\\'.format(
                'Source')
            m_RootPath_t = RootPath + '\XCO{}\\SZA{}_Albedo{}\\'.format(CarbonRegion['Source']['TXCO2'], _SZA,
                                                                        _Albedo)

            [re0, re1, re2, re3, re4, re5, re6, re7] = offset_XCO2Error(m_RootPath_t, _Type)
            _change_index = re0
            _SNR_Aver.append(re1)
            _ESNR_Aver.append(re2)
            _TSNR_Aver.append(re3)
            _SNR_XCO2_Error.append(re4)
            _SNR_XCO2_Error30.append(re5)
            _Sync_XCO2_Error.append(re6)
            _XCO2_Error_equ.append(re7)
            _XCO2_RelError_equ.append(np.asarray(re7) / re4)
            _XCO2_RelError_sub.append(np.asarray(re7) - re4)
            _label.append('({:d},{:.2f})'.format(_SZA, _Albedo))

    # _label = pds.MultiIndex.from_tuples(_label)
    if _Type == -1:
        out_data_snr = pds.DataFrame(_SNR_Aver, index=_label, columns=['SNR_Aver'])
        out_data_snr.index.name = 'SZA_Albedo'
        out_data_snr.to_csv('./Result_data/SNR_Aver.csv', sep=',')
        print(">>Output file: ./Result_data/SNR_Aver.csv")
        out_data_snr_xco2 = pds.DataFrame(_SNR_XCO2_Error, index=_label, columns=['SNR_XCO2Error'])
        out_data_snr_xco2.index.name = 'SZA_Albedo'
        out_data_snr_xco2.to_csv('./Result_data/SNR_XCO2Error.csv', sep=',')
        print(">>Output file: ./Result_data/SNR_XCO2Error.csv")
        # out_data_snr30_xco2 = pds.DataFrame(_SNR_XCO2_Error30, index=_label, columns=['SNR_XCO2Error'])
        # out_data_snr30_xco2.index.name = 'SZA_Albedo'
        # out_data_snr30_xco2.to_csv('./Result_data/SNR_XCO2Error30.csv', sep=',')
        # print(">>Output file: ./Result_data/SNR_XCO2Error30.csv")

        # out_data_sync_xco2 = pds.DataFrame(_Sync_XCO2_Error, index=_label, columns=['Sync_XCO2Error'])
        # out_data_sync_xco2.index.name = 'SZA_Albedo'
        # out_data_sync_xco2.to_csv('./Result_data/Sync_XCO2Error_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}.csv'.format(
        #     RC_define.Sync_Gain1Offset_level,
        #     RC_define.Sync_Offset_OffsetLevel,
        #     RC_define.Sync_Gain2 * 1e11,
        #     RC_define.Sync_DarkOffset_level,
        #     RC_define.Sync_RelCal_OffsetLevel), sep=',')
        # print('>>Output file: ./Result_data/Sync_XCO2Error_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}.csv'.format(
        #     RC_define.Sync_Gain1Offset_level,
        #     RC_define.Sync_Offset_OffsetLevel,
        #     RC_define.Sync_Gain2 * 1e11,
        #     RC_define.Sync_DarkOffset_level,
        #     RC_define.Sync_RelCal_OffsetLevel))
    else:
        out_data_esnr = pds.DataFrame(data=_ESNR_Aver, index=_label, columns=_change_index)
        out_data_esnr.index.name = 'SZA_Albedo'
        out_data_esnr.to_csv('./Result_data/{}_ESNRAver.csv'.format(TypeName[_Type]), sep=',')
        print(">>Output file: ./Result_data/{}_ESNRAver.csv".format(TypeName[_Type]))

        out_data_tsnr = pds.DataFrame(data=_TSNR_Aver, index=_label, columns=_change_index)
        out_data_tsnr.index.name = 'SZA_Albedo'
        out_data_tsnr.to_csv('./Result_data/{}_TSNRAver.csv'.format(TypeName[_Type]), sep=',')
        print(">>Output file: ./Result_data/{}_TSNRAver.csv".format(TypeName[_Type]))

        out_data_esnr_xco2 = pds.DataFrame(data=_XCO2_Error_equ, index=_label, columns=_change_index)
        out_data_esnr_xco2.index.name = 'SZA_Albedo'
        out_data_esnr_xco2.to_csv('./Result_data/{}_XCO2Error.csv'.format(TypeName[_Type]), sep=',')
        print(">>Output file: ./Result_data/{}_XCO2Error.csv".format(TypeName[_Type]))

        out_data_esnr_relxco2 = pds.DataFrame(data=_XCO2_RelError_equ, index=_label, columns=_change_index)
        out_data_esnr_relxco2.index.name = 'SZA_Albedo'
        out_data_esnr_relxco2.to_csv('./Result_data/{}_RelXCO2Error.csv'.format(TypeName[_Type]), sep=',')
        print(">>Output file: ./Result_data/{}_RelXCO2Error.csv".format(TypeName[_Type]))

        out_data_esnr_relxco2 = pds.DataFrame(data=_XCO2_RelError_sub, index=_label, columns=_change_index)
        out_data_esnr_relxco2.index.name = 'SZA_Albedo'
        out_data_esnr_relxco2.to_csv('./Result_data/{}_RelXCO2Error_sub.csv'.format(TypeName[_Type]), sep=',')
        print(">>Output file: ./Result_data/{}_RelXCO2Error_sub.csv".format(TypeName[_Type]))


def data_init(_type):
    SNR_aver_fp = './Result_data/SNR_Aver_rec.csv'
    SNR_XCO2Error_fp = './Result_data/SNR_XCO2Error.csv'
    # SNR_XCO2Error30_fp = './Result_data/SNR_XCO2Error30.csv'
    # Sync_XCO2Error_fp = './Result_data/Sync_XCO2Error_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}.csv'.format(
    #     RC_define.Sync_Gain1Offset_level,
    #     RC_define.Sync_Offset_OffsetLevel,
    #     RC_define.Sync_Gain2 * 1e11,
    #     RC_define.Sync_DarkOffset_level,
    #     RC_define.Sync_RelCal_OffsetLevel)
    ESNR_aver_fp = './Result_data/{}_ESNRAver.csv'.format(TypeName[_type])
    TSNR_aver_fp = './Result_data/{}_TSNRAver.csv'.format(TypeName[_type])
    Offset_XCO2Error_fp = './Result_data/{}_XCO2Error.csv'.format(TypeName[_type])

    def get_values(_fp, SZA_list, Albedo_list):
        _df = pds.read_table(_fp, header=0, index_col=0, sep=',')
        _data = [[] for i in range(len(SZA_list))]
        _data_index = [[] for i in range(len(SZA_list))]
        for (_sza, i) in zip(SZA_list, range(len(SZA_list))):
            for (_albedo, j) in zip(Albedo_list, range(len(Albedo_list))):
                _data[i].append(_df.loc['({:d},{:.2f})'.format(_sza, _albedo)])
                _data_index[i].append('({:d},{:.2f})'.format(_sza, _albedo))
        return [np.asarray(_data), np.asarray(_data_index), np.asarray(_df.columns)]

    SNR_aver_data = get_values(SNR_aver_fp, m_SZA, m_Albedo)[0]
    SNR_XCO2Error_data = get_values(SNR_XCO2Error_fp, m_SZA, m_Albedo)[0]
    # SNR_XCO2Error30_data = get_values(SNR_XCO2Error30_fp, m_SZA, m_Albedo)[0]
    # Sync_XCO2Error_data = get_values(Sync_XCO2Error_fp, m_SZA, m_Albedo)[0]
    ESNR_aver_data = get_values(ESNR_aver_fp, m_SZA, m_Albedo)[0]
    TSNR_aver_data = get_values(TSNR_aver_fp, m_SZA, m_Albedo)[0]
    [Offset_XCO2Error_data, data_index, data_col] = get_values(Offset_XCO2Error_fp, m_SZA, m_Albedo)
    global OFFSET_LEVEL_ALL
    OFFSET_LEVEL_ALL = np.asarray(list(map(float, data_col)))
    for i in range(len(m_SZA)):
        for j in range(len(m_Albedo)):
            SNR_AVER_ALL[i].append(1/SNR_aver_data[i, j][0])
            SNR_XCO2_ALL[i].append(SNR_XCO2Error_data[i, j][0])
            # SNR_XCO2_ALL30[i].append(SNR_XCO2Error30_data[i, j][0])
            # Sync_XCO2_ALL[i].append(Sync_XCO2Error_data[i, j][0])
            # Sync_REL_XCO2_ALL[i].append(Sync_XCO2Error_data[i, j][0] / SNR_XCO2Error_data[i, j][0])
            ESNR_XCO2_ALL[i].append(Offset_XCO2Error_data[i, j])
            ESNR_AVER_ALL[i].append(1 / ESNR_aver_data[i][j])
            TSNR_AVER_ALL[i].append(1 / TSNR_aver_data[i][j])
            ESNR_REL_XCO2_ALL[i].append(Offset_XCO2Error_data[i][j] / SNR_XCO2Error_data[i][j])
            ESNR_REL_SUB_XCO2_ALL[i].append(Offset_XCO2Error_data[i][j] - SNR_XCO2Error_data[i][j])
            INDEX_ALL[i].append(data_index[i, j])


def type_data_init():
    Gain1Offset_level = format(RC_define.Sync_Gain1Offset_level, '.3f')  # 绝对辐射定标精度
    Offset_OffsetLevel = format(RC_define.Sync_Offset_OffsetLevel, '.3f')  # 正向影响CorRad
    Gain2 = format(RC_define.Sync_Gain2 * 1e11, '.3f')  # 负向影响CorRad
    Gain2_INL = format(RC_define.Sync_Gain2_INL, '.5f')  # 负向影响CorRad
    DarkOffset_level = format(RC_define.Sync_DarkOffset_level, '.3f')  # 正向影响CorRad
    RelCal_OffsetLevel = format(RC_define.Sync_RelCal_OffsetLevel, '.4f')  # 通道间相对辐射定标精度

    type_offset_level = [Gain1Offset_level, Offset_OffsetLevel, Gain2_INL, DarkOffset_level, RelCal_OffsetLevel]
    for _type in [0, 1, 2, 3, 4]:
        _type_rel_error = np.asarray(
            data_silce_OffsetLevel(_type, type_offset_level[_type]).values).reshape(len(m_SZA), len(m_Albedo))
        Type_REL_XCO2_ALL.append(_type_rel_error)


def data_silce_SZA_Albedo(_data, _SZA_idx, _Albedo_idx):
    return np.asarray([[_data[sza_idx][albedo_idx] for albedo_idx in _Albedo_idx] for sza_idx in _SZA_idx])


def data_silce_OffsetLevel(_type, _offset_idx):
    Offset_XCO2Error_fp = './Result_data/{}_RelXCO2Error_sub.csv'.format(TypeName[_type])
    if _type == 2:
        Offset_XCO2Error_fp = './Result_data/{}_RelXCO2Error_sub.csv'.format(TypeName[_type])
    _df = pds.read_table(Offset_XCO2Error_fp, header=0, index_col=0, sep=',')
    return _df.loc[:, _offset_idx]


def data_value(_type, _SZA_value, _Albedo_value, _offset_value):
    Offset_XCO2Error_fp = './Result_data/{}_XCO2Error.csv'.format(TypeName[_type])
    _df = pds.read_table(Offset_XCO2Error_fp, header=0, index_col=0, sep=',')
    row_key = '({},{})'.format(_SZA_value, _Albedo_value)
    col_key = '{}'.format(_offset_value)
    return _df.loc[row_key, col_key]


def snr_data_value(_SZA_value, _Albedo_value):
    SNR_Aver_fp = './Result_data/SNR_Aver.csv'
    _df = pds.read_table(SNR_Aver_fp, header=0, index_col=0, sep=',')
    row_key = '({},{:.2f})'.format(_SZA_value, _Albedo_value)
    return _df.loc[row_key, 'SNR_Aver']


TypeName = ['Gain1Offset', 'OffsetOffset', 'Gain2Offset', 'DarkDNOffset', 'RelCal', 'ILSnOffset', 'ILSBottomBulge',
            'ILSTopDepress', 'WLoffset', 'ResOffset']
m_SZA = [10, 20, 30, 40, 50, 60, 70]
m_Albedo = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
# 信噪比均值List (SZA*Albedo)
SNR_AVER_ALL = [[] for i in range(len(m_SZA))]
# 由信噪比产生的XCO2误差List (SZA*Albedo)
SNR_XCO2_ALL = [[] for i in range(len(m_SZA))]
# 由信噪比(考虑吸收线30)产生的XCO2误差List (SZA*Albedo)
SNR_XCO2_ALL30 = [[] for i in range(len(m_SZA))]
# 由综合定标误差产生的XCO2误差List (SZA*Albedo)
Sync_XCO2_ALL = [[] for i in range(len(m_SZA))]
# 由综合定标误差产生的与由信噪比产生的XCO2误差比值List (SZA*Albedo*diff_level)
Sync_REL_XCO2_ALL = [[] for i in range(len(m_SZA))]
# 综合定标误差中各定标误差源相对XCO2误差 (Type*SZA*Albedo)
Type_REL_XCO2_ALL = []
# 定标不确定度&&信噪比产生的XCO2误差List (SZA*Albedo*diff_level)
ESNR_XCO2_ALL = [[] for i in range(len(m_SZA))]
# 由定标不确定度综合信噪比产生的与由信噪比产生的XCO2误差比值List (SZA*Albedo*diff_level)
ESNR_REL_XCO2_ALL = [[] for i in range(len(m_SZA))]
ESNR_REL_SUB_XCO2_ALL = [[] for i in range(len(m_SZA))]
# 等效信噪比均值List (SZA*Albedo*diff_level)
ESNR_AVER_ALL = [[] for i in range(len(m_SZA))]
# 综合信噪比均值List (SZA*Albedo*diff_level)
TSNR_AVER_ALL = [[] for i in range(len(m_SZA))]
# 定标不确定度等级List (diff_level)
OFFSET_LEVEL_ALL = np.asarray([])
# SZA&&Albedo下标List (SZA*Albedo)
INDEX_ALL = [[] for i in range(len(m_SZA))]

if __name__ == '__main__':

    # 0:一阶辐射定标增益偏移, 1:辐射定标偏置偏移, 2:非线性度测量误差
    # 3:暗背景测量偏移, 4:通道间相对辐射定标不确定度, 5:ILS超高斯阶次偏移
    # 6:ILS不规则性 BottomBulge, 7:ILS不规则性 TopDepress, 8:中心波长偏移, 9:光谱分辨率展宽
    m_Type = 7
    # out_XCO2Error(m_Type)
    data_init(m_Type)

    # 综合辐射定标误差产生影响分析
    # type_data_init()
    # for sza_t in [0, 1, 2, 3, 4, 5, 6, 7]:
    #     for albedo_t in [0, 1, 2, 3, 4, 5, 6]:
    #         type_relError = []
    #         for _type in [0, 1, 2, 3, 4]:
    #             type_relError.append(Type_REL_XCO2_ALL[_type][sza_t][albedo_t])
    #         type_relError = np.asarray(type_relError)
    #         print(type_relError, np.sum(type_relError))
    #         # print(math.sqrt(np.average(type_relError**2)))
    #         print(Sync_REL_XCO2_ALL[sza_t][albedo_t])

    # SNR
    # fig, ax = RC_figure.map_SNR(m_SZA, m_Albedo, SNR_AVER_ALL)

    # SNR30_XCO2 绝对误差(吸收线 1,30)
    # fig, ax = RC_figure.map_SNR_XCO2_2(m_SZA, m_Albedo, SNR_XCO2_ALL)
    # fig, ax = RC_figure.map_SNR_XCO2(m_SZA, m_Albedo, SNR_XCO2_ALL, 1)
    # fig, ax = RC_figure.map_SNR_XCO2(m_SZA, m_Albedo, SNR_XCO2_ALL30, 30)

    # 综合定标误差 Sync_XCO2 相对误差
    # fig, ax = RC_figure.map_Sync_relError(m_SZA, m_Albedo, np.asarray(Sync_XCO2_ALL), False)
    # fig, ax = RC_figure.map_Sync_relError(m_SZA, m_Albedo, np.asarray(Sync_XCO2_ALL)-np.asarray(SNR_XCO2_ALL), True)


    # 2*4组RelError曲线
    m_SZA_idx = [2, 6]  # 30,70
    m_Albedo_idx = [0, 2, 4, 6]  # 0.05,0.2,0.4,0.6
    _SZA = [m_SZA[i] for i in m_SZA_idx]
    _Albedo = [m_Albedo[i] for i in m_Albedo_idx]
    ESNR_AVER_SILCE = data_silce_SZA_Albedo(ESNR_AVER_ALL, m_SZA_idx, m_Albedo_idx)
    TSNR_AVER_SILCE = data_silce_SZA_Albedo(TSNR_AVER_ALL, m_SZA_idx, m_Albedo_idx)
    ESNR_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    ESNR_REL_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_REL_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    ESNR_REL_SUB_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_REL_SUB_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    INDEX_SILCE = data_silce_SZA_Albedo(INDEX_ALL, m_SZA_idx, m_Albedo_idx)
    if m_Type in [2,3]:
        RC_figure.line_RelError(OFFSET_LEVEL_ALL[2:-2] * 100, ESNR_REL_XCO2_SILCE[:, :, 2:-2], INDEX_SILCE, TypeName[m_Type], m_Type)
    elif m_Type in [0, 1, 4, 6, 7]:
        RC_figure.line_RelError(OFFSET_LEVEL_ALL * 100, ESNR_REL_XCO2_SILCE, INDEX_SILCE, TypeName[m_Type], m_Type)
    elif m_Type in [5]:
        RC_figure.line_RelError(OFFSET_LEVEL_ALL, ESNR_REL_XCO2_SILCE, INDEX_SILCE, TypeName[m_Type], m_Type)
    elif m_Type in [8]:
        RC_figure.line_RelError(OFFSET_LEVEL_ALL*1000, ESNR_REL_XCO2_SILCE, INDEX_SILCE, TypeName[m_Type], m_Type)
    elif m_Type in [9]:
        RC_figure.line_RelError(OFFSET_LEVEL_ALL[5:,]*1000, ESNR_REL_XCO2_SILCE[:, :, 5:,], INDEX_SILCE, TypeName[m_Type], m_Type)

    # 2*4组TSNR/SNR曲线
    SNR_AVER_SILCE = [[] for i in range(len(m_SZA_idx))]
    for (i, k) in zip(m_SZA_idx, range(len(m_SZA_idx))):
        for j in m_Albedo_idx:
            SNR_AVER_SILCE[k].append(np.full(len(OFFSET_LEVEL_ALL), snr_data_value(m_SZA[i], m_Albedo[j])))
    if m_Type in [2, 3]:
        RC_figure.line_ReTSNR2(OFFSET_LEVEL_ALL[2:-2] * 100, (TSNR_AVER_SILCE/SNR_AVER_SILCE)[:, :, 2:-2], INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [0, 1, 4, 6, 7]:
        RC_figure.line_ReTSNR2(OFFSET_LEVEL_ALL * 100, (TSNR_AVER_SILCE/SNR_AVER_SILCE), INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [5]:
        RC_figure.line_ReTSNR2(OFFSET_LEVEL_ALL, (TSNR_AVER_SILCE / SNR_AVER_SILCE), INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [8, 9]:
        RC_figure.line_ReTSNR2(OFFSET_LEVEL_ALL*1000, (TSNR_AVER_SILCE / SNR_AVER_SILCE), INDEX_SILCE,
                               TypeName[m_Type], m_Type)
        print(SNR_AVER_SILCE,TSNR_AVER_SILCE)


    # 2*4组SubError曲线
    if m_Type in [2, 3]:
        RC_figure.line_SubError(OFFSET_LEVEL_ALL[2:-2] * 100, ESNR_REL_SUB_XCO2_SILCE[:, :, 2:-2], INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [0, 1, 4, 6, 7]:
        RC_figure.line_SubError(OFFSET_LEVEL_ALL * 100, ESNR_REL_SUB_XCO2_SILCE, INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [5]:
        RC_figure.line_SubError(OFFSET_LEVEL_ALL, ESNR_REL_SUB_XCO2_SILCE, INDEX_SILCE,
                               TypeName[m_Type], m_Type)
    elif m_Type in [8, 9]:
        RC_figure.line_SubError(OFFSET_LEVEL_ALL*1000, ESNR_REL_SUB_XCO2_SILCE, INDEX_SILCE,
                               TypeName[m_Type], m_Type)


    # 1*5组TSNR,TSNR/SNR曲线
    m_SZA_idx = [6]  # 60
    m_Albedo_idx = [0, 1, 2, 4, 6]  # 0.05,0.1,0.2,0.4,0.6
    ESNR_AVER_SILCE = data_silce_SZA_Albedo(ESNR_AVER_ALL, m_SZA_idx, m_Albedo_idx)
    TSNR_AVER_SILCE = data_silce_SZA_Albedo(TSNR_AVER_ALL, m_SZA_idx, m_Albedo_idx)
    INDEX_SILCE = data_silce_SZA_Albedo(INDEX_ALL, m_SZA_idx, m_Albedo_idx)
    SNR_AVER_SILCE = []
    for i in m_SZA_idx:
        for j in m_Albedo_idx:
            SNR_AVER_SILCE.append(np.full(len(OFFSET_LEVEL_ALL), snr_data_value(m_SZA[i], m_Albedo[j])))
    # RC_figure.line_TSNR(OFFSET_LEVEL_ALL * 100, TSNR_AVER_SILCE, SNR_AVER_SILCE, INDEX_SILCE, TypeName[m_Type], m_Type)
    # RC_figure.line_ReTSNR(OFFSET_LEVEL_ALL * 100, TSNR_AVER_SILCE/SNR_AVER_SILCE, INDEX_SILCE, TypeName[m_Type], m_Type)

    # 绘制热力图
    m_SZA_idx = [0, 1, 2, 3, 4, 5, 6]
    m_Albedo_idx = [0, 1, 2, 4, 5, 6]
    _SZA = [m_SZA[i] for i in m_SZA_idx]
    _Albedo = [m_Albedo[i] for i in m_Albedo_idx]

    # # XCO2绝对误差
    ESNR_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    if m_Type in [2, 3]:
        fig, ax = RC_figure.map_AbsError(_SZA, OFFSET_LEVEL_ALL[2:-2] * 100, _Albedo,
                                         np.transpose(ESNR_XCO2_SILCE, (1, 0, 2))[:, :, 2:-2], m_Type)
    elif m_Type in [0, 1, 4,6, 7]:
        fig, ax = RC_figure.map_AbsError(_SZA, OFFSET_LEVEL_ALL * 100, _Albedo,
                                         np.transpose(ESNR_XCO2_SILCE, (1, 0, 2)), m_Type)
    elif m_Type in [5]:
        fig, ax = RC_figure.map_AbsError(_SZA, OFFSET_LEVEL_ALL, _Albedo,
                                         np.transpose(ESNR_XCO2_SILCE, (1, 0, 2)), m_Type)
    elif m_Type in [8, 9]:
        fig, ax = RC_figure.map_AbsError(_SZA, OFFSET_LEVEL_ALL*1000, _Albedo,
                                         np.transpose(ESNR_XCO2_SILCE, (1, 0, 2)), m_Type)

    # XCO2相对误差
    # ESNR_REL_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_REL_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    # if m_Type in [2, 3]:
    #     fig, ax = RC_figure.map_RelError(_SZA, OFFSET_LEVEL_ALL[2:-2] * 100, _Albedo,
    #                                      np.transpose(ESNR_REL_XCO2_SILCE, (1, 0, 2))[:, :, 2:-2], m_Type)
    # elif m_Type in [0, 1, 4, 6, 7]:
    #     fig, ax = RC_figure.map_RelError(_SZA, OFFSET_LEVEL_ALL * 100, _Albedo,
    #                                      np.transpose(ESNR_REL_XCO2_SILCE, (1, 0, 2)), m_Type)
    # elif m_Type in [5]:
    #     fig, ax = RC_figure.map_RelError(_SZA, OFFSET_LEVEL_ALL, _Albedo,
    #                                      np.transpose(ESNR_REL_XCO2_SILCE, (1, 0, 2)), m_Type)
    # elif m_Type in [8, 9]:
    #     fig, ax = RC_figure.map_RelError(_SZA, OFFSET_LEVEL_ALL*1000, _Albedo,
    #                                      np.transpose(ESNR_REL_XCO2_SILCE, (1, 0, 2)), m_Type)

    # XCO2相对误差 (部分)
    # m_Albedo_idx = [0, 1, 2]
    # _Albedo = [m_Albedo[i] for i in m_Albedo_idx]
    # ESNR_REL_XCO2_SILCE = data_silce_SZA_Albedo(ESNR_REL_XCO2_ALL, m_SZA_idx, m_Albedo_idx)
    # fig, ax = RC_figure.map_part_RelError(_SZA, OFFSET_LEVEL_ALL * 100, _Albedo,
    #                                       np.transpose(ESNR_REL_XCO2_SILCE, (1, 0, 2)), m_Type)
    plt.show()
