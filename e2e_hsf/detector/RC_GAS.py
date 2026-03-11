import math
import os
import os.path
import re
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_ESNR
import RC_define
import RC_math
import RC_snr
import RC_xco2
import m_ils

m_TextBox = {
    'facecolor': 'white',
    'edgecolor': 'black',
    'boxstyle': 'round'
}
H = RC_define.H
C = RC_define.C
PI = RC_define.PI


class GAS2:
    # 所有类对象共用变量
    SepcInfo = RC_define.InstruInfo
    SciaSpecInfo = RC_define.SciaSpecInfo
    SolaWL_Del = RC_define.SolaWL_Del
    DelWL = 0.2  # ILS最大截至波长 (nm)
    SampleRate = RC_define.SampleRate  # 光谱采样率
    ADbit = 14  # 14bit量化
    Pixel_Merge = 12  # 像元合并数

    def __init__(self, _fp, simplify=None):
        self.simplify = simplify
        # 各类对象独立变量
        self.SZA = RC_define.SZA
        self.Albedo = RC_define.Albedo

        self.ILS_n = 3.14  # 超高斯ILS阶次
        self.ILS_type = 'Normal'  # 'Normal':正常超高斯, 'TopDepress':顶部凹陷, 'BottomBulge':底部凸起
        self.ILS_param = {
            'Normal': [1, 0, self.ILS_n],  # [a, b, n]
            'TopDepress': [0.01, 0.002, 2, 0.05],
            'BottomBulge': [0.05, 0, self.ILS_n, 1.5],  # [a_mod, b_mod, n_mod, fwhm_mod/fwhm]
        }
        self.ILS_DiffIndex = 0.0

        self.WLOffset = 0.0     # 设置整体波长偏移量
        self.ResOffset = 0.0  # 设置光谱分辨率偏移量

        self.Gain1_Rad = {}
        self.Gain1_OffsetLevel = 0.0  # 辐射定标增益偏移量
        self.Offset_Rad = {}
        self.Offset_OffsetLevel = 0.00  # 辐射定标偏置偏移量
        self.Gain2_Rad = {
            'B1': 0.0,
            'B2': 0.0,
            'B3': 0.0,
            'B4': 0.0,
        }  # 辐射定标二阶增益系数
        self.DarkDN_offset_level = 0.00  # 测量时暗背景系统噪声水平(像元合并前)

        self.Solar_BRDF = {
            'B1': 0.15 * PI,
            'B2': 0.15 * PI,
            'B3': 0.15 * PI,
            'B4': 0.15 * PI,
        }  # 对日定标观测 BRDF衰减系数 [0.15/sr]

        self.DataPath = _fp
        self._intfn = self.DataPath + '\\intensity.dat'
        self._irradfn = os.path.join(self.DataPath, 'irradiance.dat')
        self._BandIrrad = {}
        self._BandInt = {}
        self._BandILS = {}
        self._BandRad = {}
        self._BandSolarRad = {}
        self._BandDN = {}
        self._BandSolarDN = {}
        self._BandCorRad = {}
        self._BandSolarCorRad = {}
        self._BandSNR = {}

        if simplify:
            print('>>>>Simplify GAS2类对象构建: %s' % self.DataPath)
            for bName in ['B2']:
                self.Band_Irrad(bName)
                self.Band_Int(bName)
                self.Band_ILS(bName, 'Normal')
                self.Band_Rad(bName)
            return

        print('>>>>GAS2类对象构建: {}\n*******************\n***SZA：{}\n****Albedo：{}\n****ILS_n:{}\n****ILS_type:{}\n'
              '****Gain1_OffsetLevel:{}\n****Offset_OffsetLevel:{}\n****DarkDN_offset_level:{}\n*******************'
              .format(self.DataPath, self.SZA / RC_define.PI * 180, self.Albedo, self.ILS_n, self.ILS_type,
                      self.Gain1_OffsetLevel, self.Offset_OffsetLevel, self.DarkDN_offset_level))

        for bName in self.SepcInfo.keys():
            if self.Band_Irrad(bName):
                if self.Band_Int(bName) and self.Band_ILS(bName, self.ILS_type):
                    if self.Band_Rad(bName) and self.Band_SNR(bName):
                        if self.Band_DN(bName) and self.Band_Gain(bName):
                            if self.Band_CorRad(bName):
                                print('>>>>{}:GAS2类对象构建完成!'.format(bName))
                            else:
                                print('ERROR: Band_CorRad[{0}] has not been defined!'.format(bName))
                        else:
                            print('ERROR: Band_DN[{0}] or Band_Gain[{0}] has not been defined!'.format(bName))
                    else:
                        print('ERROR: Band_Rad[{0}] or Band_SNR[{0}] has not been defined!'.format(bName))
                else:
                    print('ERROR: Band_Int[{0}] or _BandILS[{0}] has not been defined!'.format(bName))
            else:
                print('ERROR: Band_Irrad[{0}] has not been defined!'.format(bName))

    # 参数标准化(不增加任何误差源)
    def Param_Typical(self):
        self.ILS_n = 3.14
        self.ILS_type = 'Normal'
        self.Gain1_OffsetLevel = 0.0
        self.Offset_OffsetLevel = 0.0
        self.DarkDN_offset_level = 0.0
        self.Gain2_Rad = {
            'B1': 0.0,
            'B2': 0.0,
            'B3': 0.0,
        }  # 辐射校正 2阶增益系数
        self.Solar_BRDF = {
            'B1': 0.15 * PI,
            'B2': 0.15 * PI,
            'B3': 0.15 * PI,
        }  # 对日定标观测 BRDF衰减系数 [0.15/sr]
        for bName in self.SepcInfo.keys():
            self.Band_ILS(bName, 'Normal')
            self.Band_Rad(bName)
            self.Band_SNR(bName)
            self.Band_DN(bName)
            self.Band_CorRad(bName)
            print('>>>>%s: GAS-2参数标准化完成!' % bName)

    # irradiance.dat解包, 提取各谱段太阳光谱
    # self._BandIrrad[name]{'WAVELEN'(nm), 'IRRAD'(W/m2/nm), 'PHOTON'(photon/s/m^2/um)}
    def Band_Irrad(self, name):
        _frmIrrad = pds.read_table(self._irradfn, sep='\s+', skiprows=2, header=None, encoding='utf-8')
        _frmIrrad['WAVELEN'] = _frmIrrad[0]
        _frmIrrad['IRRAD'] = _frmIrrad[1]
        SolaWL_Del = 1
        self._BandIrrad[name] = pds.DataFrame()
        self._BandIrrad[name]['WAVELEN'] = _frmIrrad['WAVELEN'][
            (_frmIrrad['WAVELEN'] + SolaWL_Del > self.SepcInfo[name][0]) & (
                    _frmIrrad['WAVELEN'] - SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandIrrad[name]['IRRAD'] = _frmIrrad['IRRAD'][
            (_frmIrrad['WAVELEN'] + SolaWL_Del > self.SepcInfo[name][0]) & (
                    _frmIrrad['WAVELEN'] - SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandIrrad[name]['PHOTON'] = self._BandIrrad[name]['IRRAD'] / (
                H * C / self._BandIrrad[name]['WAVELEN'] * 1E9) * 1E3
        print('>>>>%s: SCIATRAN 太阳光谱irradiance.dat 解包完成!' % name)
        return True

    # intensity.dat解包, 提取各谱段仿真光谱
    # self._BandInt[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def Band_Int(self, name):
        _frmInt = pds.read_table(self._intfn, sep='\s+', skiprows=3, header=None, encoding='utf-8')
        _frmInt['WAVELEN'] = _frmInt[0]
        _frmInt['RAD'] = _frmInt[1]
        self._BandInt[name] = pds.DataFrame()
        self._BandInt[name]['WAVELEN'] = _frmInt['WAVELEN'][
            (_frmInt['WAVELEN'] + self.SolaWL_Del > self.SepcInfo[name][0]) & (
                    _frmInt['WAVELEN'] - self.SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandInt[name]['RAD'] = _frmInt['RAD'][
            (_frmInt['WAVELEN'] + self.SolaWL_Del > self.SepcInfo[name][0]) & (
                    _frmInt['WAVELEN'] - self.SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandInt[name]['PHOTON'] = self._BandInt[name]['RAD'] / (
                H * C / self._BandInt[name]['WAVELEN'] * 1E9) * 1E3
        self._BandInt[name]['RAD_NOR'] = self._BandInt[name]['RAD'] / \
                                         (self._BandIrrad[name]['IRRAD'] / math.pi * math.cos(
                                             self.SZA))  # 太阳归一化辐亮度
        self._BandInt[name]['PHOTON_NOR'] = self._BandInt[name]['PHOTON'] / \
                                            (self._BandIrrad[name]['PHOTON'] / math.pi * math.cos(
                                                self.SZA))  # 太阳归一化辐亮度
        self._BandInt[name]['TRANS'] = self._BandInt[name]['PHOTON'] / \
                                       (self._BandIrrad[name]['PHOTON'] / math.pi * math.cos(
                                           self.SZA) * self.Albedo)  # 透过率计算 (*Albedo=太阳归一化辐亮度)
        print('>>>>%s: SCIATRAN 仿真大气吸收光谱intensity.dat 解包完成!' % name)
        return True

    # 设置各谱段ILS (增加ILS标定值与实际值误差)
    # self._BandILS[name]{'ILS_Type','Diff_Index', 'FWHM', 'ILS_N', 'ILS_c', 'ILS_X', 'ILS_Y'}
    def Band_ILS(self, name, _ILS_type='Normal'):
        self._BandILS[name] = pds.DataFrame()
        _x = np.arange(-self.DelWL, self.DelWL + self.SciaSpecInfo[name][2], self.SciaSpecInfo[name][2])
        a = self.ILS_param['Normal'][0]
        b = self.ILS_param['Normal'][1]
        n = self.ILS_n
        fwhm = self.SepcInfo[name][2] + self.ResOffset      # 光谱分辨率考虑展宽效应

        # 权重函数卷积时采用同样 FWHM
        if self.simplify:
            fwhm = self.SepcInfo[name][2] + RC_define.m_ResOffset
            print(f'>>>>{name}: Band_ILS ****************** m_ResOffset = {RC_define.m_ResOffset} nm')

        _c = fwhm / (2 * pow(2, 0.5) * pow(math.log(2, math.e), 1 / n))

        if name == 'B2':
            print(f'>>>>{name}: Band_ILS ****************** ResOffset = {self.ResOffset} nm')

        a_mod = self.ILS_param[_ILS_type][0]
        b_mod = self.ILS_param[_ILS_type][1]
        n_mod = self.ILS_param[_ILS_type][2]
        fwhm_mod = fwhm
        if _ILS_type == 'TopDepress':
            fwhm_mod = self.ILS_param[_ILS_type][3] * fwhm
            _y, _Diff_Index = m_ils.ModGauss_TopDepress(_x, [a, b, fwhm, n], [a_mod, b_mod, fwhm_mod, n_mod])
        elif _ILS_type == 'BottomBulge':
            fwhm_mod = self.ILS_param[_ILS_type][3] * fwhm
            _y, _Diff_Index = m_ils.ModGauss_BottomBulge(_x, [a, b, fwhm, n], [a_mod, b_mod, fwhm_mod, n_mod])
        else:
            _y = m_ils.super_gaussian(_x, [a, b, fwhm, n])
            _Diff_Index = 0.0

        if name == 'B2':
            self.ILS_DiffIndex = _Diff_Index
            print('>>>>{}: Band_ILS ******************ILS_n={}, ILS_Type={}, a_mod={}, Diff_Index={}'.format(
                name, self.ILS_n, _ILS_type, a_mod, _Diff_Index))

        self._BandILS[name]['ILS_Type'] = _ILS_type
        self._BandILS[name]['Diff_Index'] = _Diff_Index
        self._BandILS[name]['a'] = a
        self._BandILS[name]['b'] = b
        self._BandILS[name]['ILS_c'] = _c
        self._BandILS[name]['FWHM'] = fwhm
        self._BandILS[name]['ILS_N'] = self.ILS_n
        self._BandILS[name]['a_mod'] = a_mod
        self._BandILS[name]['b_mod'] = b_mod
        self._BandILS[name]['FWHM_mod'] = fwhm_mod
        self._BandILS[name]['ILS_N_mod'] = n_mod
        self._BandILS[name]['ILS_X'] = _x
        self._BandILS[name]['ILS_Y'] = _y

        print('>>>>%s: 谱段ILS初始化完成!' % name)
        return True

    # 各谱段SCIATRAN仿真光谱与ILS卷积
    # self._BandSolarRad[name]{'WAVELEN'(nm),'IRRAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr)}
    # self._BandRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def Band_Rad(self, name):
        self._BandRad[name] = pds.DataFrame()
        SampleWL = np.arange(self.SepcInfo[name][0], self.SepcInfo[name][1],
                             self.SepcInfo[name][2] / self.SampleRate[name]) + self.WLOffset    # 波长表增加偏移量 self.WLOffset
        convRad = np.zeros(SampleWL.size, dtype=float)
        convPho = np.zeros(SampleWL.size, dtype=float)

        if name == 'B2':
            print(f'>>>>{name}: Band_Rad ****************** WLOffset = {self.WLOffset} nm')

        ## 运行速度慢且波长偏差较大(B2最大可达0.002nm)
        # for i in range(SampleWL.size):
        #     wl_temp = SampleWL[i]
        #     ils_del = -self._BandILS[name]['ILS_X'][0]
        #     idex_min = \
        #         np.argwhere(abs(self._BandInt[name]['WAVELEN'] - (wl_temp - ils_del)) < self.SciaSpecInfo[name][2])[0][
        #             0]
        #     idex_max = \
        #         np.argwhere(abs(self._BandInt[name]['WAVELEN'] - (wl_temp + ils_del)) < self.SciaSpecInfo[name][2])[0][
        #             0]
        #     k = 0
        #     for j in range(idex_min, idex_max):
        #         convRad[i] += self._BandILS[name]['ILS_Y'][k] * self._BandInt[name]['RAD'][j]
        #         convPho[i] += self._BandILS[name]['ILS_Y'][k] * self._BandInt[name]['PHOTON'][j]
        #         k += 1
        #     convRad[i] /= np.sum(self._BandILS[name]['ILS_Y'])
        #     convPho[i] /= np.sum(self._BandILS[name]['ILS_Y'])

        ils_del = -self._BandILS[name]['ILS_X'][0]
        del_res = self.SciaSpecInfo[name][2]
        # 最大截止波长左右边界计算, 由于辐射传输模型输出光谱分辨率有限, 辐射亮度光谱与ILS波长对应卷积计算时, B2存在约0.00067nm偏差
        idxmin_left = np.searchsorted(self._BandInt[name]['WAVELEN'], SampleWL - ils_del, side='left')
        idxmin_valid_mask = self._BandInt[name]['WAVELEN'][idxmin_left] <= SampleWL - ils_del + del_res / 2
        idx_min = np.where(idxmin_valid_mask, idxmin_left, idxmin_left - 1)
        idxmax_left = np.searchsorted(self._BandInt[name]['WAVELEN'], SampleWL + ils_del, side='left')
        idxmax_valid_mask = self._BandInt[name]['WAVELEN'][idxmax_left] <= SampleWL + ils_del + del_res / 2
        idx_max = np.where(idxmax_valid_mask, idxmax_left, idxmax_left - 1)

        Sum_ILSY = np.sum(self._BandILS[name]['ILS_Y'])
        for i in range(SampleWL.size):
            k = 0
            for j in range(idx_min[i], idx_max[i]):
                convRad[i] += self._BandILS[name]['ILS_Y'][k] * self._BandInt[name]['RAD'][j]
                convPho[i] += self._BandILS[name]['ILS_Y'][k] * self._BandInt[name]['PHOTON'][j]
                k += 1
            convRad[i] /= Sum_ILSY
            convPho[i] /= Sum_ILSY

        # 计算对日观测(考虑太阳天顶角、BRDF)卷积太阳辐亮度光谱(用于太阳归一化辐亮度、透过率计算)
        self._BandSolarRad[name] = pds.DataFrame()
        self._BandSolarRad[name]['WAVELEN'] = SampleWL - self.WLOffset
        self._BandSolarRad[name]['IRRAD'] = np.asarray(self.ILS_Conv(name, self._BandIrrad[name], 'WAVELEN', 'IRRAD')
                                                       ['IRRAD']) / math.pi * math.cos(self.SZA) * self.Solar_BRDF[name]
        self._BandSolarRad[name]['PHOTON'] = np.asarray(self.ILS_Conv(name, self._BandIrrad[name], 'WAVELEN', 'PHOTON')
                                                        ['PHOTON']) / math.pi * math.cos(self.SZA) * self.Solar_BRDF[
                                                 name]

        # 先卷积对日观测光谱, 再计算对地观测太阳归一化辐亮度、透过率
        convRad_Nor = np.asarray(convRad) / (np.asarray(self._BandSolarRad[name]['IRRAD']) / self.Solar_BRDF[name])
        convPho_Nor = np.asarray(convPho) / (np.asarray(self._BandSolarRad[name]['PHOTON']) / self.Solar_BRDF[name])
        Trans = np.asarray(convRad) / (
                np.asarray(self._BandSolarRad[name]['IRRAD']) / self.Solar_BRDF[name] * self.Albedo)
        self._BandRad[name]['WAVELEN'] = SampleWL - self.WLOffset   # 波长表并未记录波长偏移
        # self._BandRad[name]['IRRAD'] = convRad
        # self._BandRad[name]['PHOTON'] = convPho
        self._BandRad[name]['RAD'] = convRad
        self._BandRad[name]['PHOTON'] = convPho
        self._BandRad[name]['RAD_NOR'] = convRad_Nor
        self._BandRad[name]['PHOTON_NOR'] = convPho_Nor
        self._BandRad[name]['TRANS'] = Trans
        print('>>>>%s: 仪器卷积光谱计算完成!' % name)
        return True

    # 输入任意谱段光谱与ILS卷积
    # (_SpecDF:输入光谱 DataFrame, key_wl:波长key, key_value:待卷积值key, SpecConv: 卷积后 DataFrame)
    def ILS_Conv(self, bname, _SpecDF, key_wl, key_value):
        SpecConv = pds.DataFrame()
        SampleWL = np.arange(self.SepcInfo[bname][0], self.SepcInfo[bname][1],
                             self.SepcInfo[bname][2] / self.SampleRate[bname])
        ConvValue = np.zeros(SampleWL.size, dtype=float)

        ils_del = -self._BandILS[bname]['ILS_X'][0]
        del_res = self.SciaSpecInfo[bname][2]

        idxmin_left = np.searchsorted(_SpecDF[key_wl], SampleWL - ils_del, side='left')
        idxmin_valid_mask = _SpecDF[key_wl][idxmin_left] <= SampleWL - ils_del + del_res / 2
        idx_min = np.where(idxmin_valid_mask, idxmin_left, idxmin_left - 1)

        idxmax_left = np.searchsorted(_SpecDF[key_wl], SampleWL + ils_del, side='left')
        idxmax_valid_mask = _SpecDF[key_wl][idxmax_left] <= SampleWL + ils_del + del_res / 2
        idx_max = np.where(idxmax_valid_mask, idxmax_left, idxmax_left - 1)

        Sum_ILSY = np.sum(self._BandILS[bname]['ILS_Y'])
        for i in range(SampleWL.size):
            k = 0
            for j in range(idx_min[i], idx_max[i]):
                ConvValue[i] += self._BandILS[bname]['ILS_Y'][k] * _SpecDF[key_value][j]
                k += 1
            ConvValue[i] /= Sum_ILSY

        SpecConv[key_wl] = SampleWL
        SpecConv[key_value] = ConvValue
        return SpecConv

    # 各谱段 DN值 (增加A/D量化误差)
    # self._BandDN[name]{'WAVELEN'(nm), 'DN'}, self._BandSolarDN[name]{'WAVELEN'(nm), 'DN'}
    def Band_DN(self, name):
        self._BandDN[name] = pds.DataFrame()
        self._BandSolarDN[name] = pds.DataFrame()
        dy_min = self.SepcInfo[name][4][0] / 1e3
        dy_max = self.SepcInfo[name][4][1] / 1e3
        bit_num = pow(2, self.ADbit)
        DarkDN = self.SepcInfo[name][5]
        dn_Rad = []
        dn_SolarRad = []
        for i in range(len(self._BandRad[name]['WAVELEN'])):
            # 假设探测器动态范围 DN值为：暗电流DN~最大量化DN, 合并像元减小A/D量化误差
            dn_temp_Rad = (self._BandRad[name]['RAD'][i] - dy_min) / (dy_max - dy_min) * (bit_num - DarkDN) + DarkDN
            dn_temp_Rad = dn_temp_Rad + (round(dn_temp_Rad) - dn_temp_Rad) * (1 / math.sqrt(self.Pixel_Merge))
            dn_Rad.append(dn_temp_Rad)

            dn_temp_SolarRad = (self._BandSolarRad[name]['IRRAD'][i] - dy_min) / (dy_max - dy_min) * (
                    bit_num - DarkDN) + DarkDN
            dn_temp_SolarRad = dn_temp_SolarRad + (round(dn_temp_SolarRad) - dn_temp_SolarRad) * (
                    1 / math.sqrt(self.Pixel_Merge))
            dn_SolarRad.append(dn_temp_SolarRad)

        self._BandDN[name]['WAVELEN'] = self._BandRad[name]['WAVELEN']
        self._BandDN[name]['DN'] = np.asarray(dn_Rad)
        self._BandSolarDN[name]['WAVELEN'] = self._BandSolarRad[name]['WAVELEN']
        self._BandSolarDN[name]['DN'] = np.asarray(dn_SolarRad)
        print('>>>>%s: A/D量化完成!' % name)
        return True

    # 各谱段辐射校正系数计算 (增加一阶辐射定标增益、偏置计算误差)
    def Band_Gain(self, name):
        dy_min = self.SepcInfo[name][4][0] / 1e3
        dy_max = self.SepcInfo[name][4][1] / 1e3
        BitNum = pow(2, self.ADbit)
        DarkDN = self.SepcInfo[name][5]

        # 一阶增益系数, 偏置计算
        self.Gain1_Rad[name] = (dy_max - dy_min) / (BitNum - DarkDN)
        self.Offset_Rad[name] = dy_min
        self.Gain1_Rad[name] = self.Gain1_Rad[name] * (1 + self.Gain1_OffsetLevel)  # (考虑增减?)
        self.Offset_Rad[name] = self.Offset_Rad[name] * (1 + self.Offset_OffsetLevel)
        if name == 'B2':
            print('>>>>{}: Band_Gain ****************** Gain1_Rad = {}, Offset_Rad = {}, Gain1_offsetLevel = {}, '
                  'Offset_offsetLevel = {}'.format(name, self.Gain1_Rad[name], self.Offset_Rad[name],
                                                   self.Gain1_OffsetLevel, self.Offset_OffsetLevel))
        print('>>>>%s: 辐射定标系数计算完成!' % name)
        return True

    # 各谱段辐射校正光谱 (增加观测暗背景偏移系统误差, 辐射增益二次项误差)
    # self._BandSolarCorRad[name]{'WAVELEN'(nm),'IRRAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr)}
    # self._BandCorRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def Band_CorRad(self, name):
        self._BandCorRad[name] = pds.DataFrame()
        self._BandSolarCorRad[name] = pds.DataFrame()

        DarkDN = self.SepcInfo[name][5]
        # 考虑仪器观测测量暗背景系统偏差
        DarkDN_offset_level_m = self.DarkDN_offset_level / math.sqrt(
            self.Pixel_Merge)  # 暗背景系统噪声水平 / sqrt(Pixel_Merge)
        DarkDN_offset = DarkDN_offset_level_m * DarkDN
        if name == 'B2':
            print('>>>>{}: Band_CorRad ****************** DarkDN = {}, DarkDN_offset_level_m = {}, DarkDN_offset = {}'
                  .format(name, DarkDN, DarkDN_offset_level_m, DarkDN_offset))
            print('>>>>{}: Band_CorRad ****************** Gain2_Rad = {}'.format(name, self.Gain2_Rad[name]))

        CorRad = []
        CorPhoton = []
        SolarCorRad = []
        SolarCorPhoton = []
        for i in range(len(self._BandDN[name]['WAVELEN'])):
            wl_temp = self._BandDN[name]['WAVELEN'][i]
            hv = H * C / (wl_temp / 1E9)
            BandDN_temp = self._BandDN[name]['DN'][i] - DarkDN + DarkDN_offset  # DarkDN_offset对CorRad起正向作用
            BandSolarDN_temp = self._BandSolarDN[name]['DN'][i] - DarkDN + DarkDN_offset
            # 辐射校正增益系数  Gain_Rad, Offset_Rad[W/m2/nm/sr]; Gain_Pho, Offset_Pho[photon/s/m^2/um/sr]
            Gain1_Rad = self.Gain1_Rad[name]
            Gain2_Rad = self.Gain2_Rad[name]
            Offset_Rad = self.Offset_Rad[name]
            Gain1_Pho = self.Gain1_Rad[name] * 1e3 / hv
            Gain2_Pho = self.Gain2_Rad[name] * 1e3 / hv
            Offset_Pho = self.Offset_Rad[name] * 1e3 / hv
            # 辐射校正(对地观测)
            # CorPhoton_temp = Offset_Pho + (BandDN_temp * Gain1_Pho) + (BandDN_temp ** 2 * Gain2_Pho)
            # CorRad_temp = Offset_Rad + (BandDN_temp * Gain1_Rad) + (BandDN_temp ** 2 * Gain2_Rad)
            CorPhoton_temp = Offset_Pho + (BandDN_temp * Gain1_Pho) + Gain2_Pho * BandDN_temp * (
                    BandDN_temp - (pow(2, self.ADbit) - DarkDN))  # Gain2对CorRad起负向作用
            CorRad_temp = Offset_Rad + (BandDN_temp * Gain1_Rad) + Gain2_Rad * BandDN_temp * (
                    BandDN_temp - (pow(2, self.ADbit) - DarkDN))
            CorPhoton.append(CorPhoton_temp)
            CorRad.append(CorRad_temp)
            # 辐射校正(对日观测)
            # SolarCorPhoton_temp = Offset_Pho + (BandSolarDN_temp * Gain1_Pho) + (BandSolarDN_temp ** 2 * Gain2_Pho)
            # SolarCorRad_temp = Offset_Rad + (BandSolarDN_temp * Gain1_Rad) + (BandSolarDN_temp ** 2 * Gain2_Rad)
            SolarCorPhoton_temp = Offset_Pho + (BandSolarDN_temp * Gain1_Pho) + Gain2_Pho * BandSolarDN_temp * (
                    BandSolarDN_temp - (pow(2, self.ADbit) - DarkDN))
            SolarCorRad_temp = Offset_Rad + (BandSolarDN_temp * Gain1_Rad) + Gain2_Rad * BandSolarDN_temp * (
                    BandSolarDN_temp - (pow(2, self.ADbit) - DarkDN))
            SolarCorPhoton.append(SolarCorPhoton_temp)
            SolarCorRad.append(SolarCorRad_temp)

        self._BandSolarCorRad[name]['WAVELEN'] = self._BandSolarDN[name]['WAVELEN']
        self._BandSolarCorRad[name]['IRRAD'] = np.asarray(SolarCorRad) / self.Solar_BRDF[name]  # 辐射校正去除BRDF衰减
        self._BandSolarCorRad[name]['PHOTON'] = np.asarray(SolarCorPhoton) / self.Solar_BRDF[name]

        CorRad_Nor = np.asarray(CorRad) / (np.asarray(self._BandSolarCorRad[name]['IRRAD']))
        CorPho_Nor = np.asarray(CorPhoton) / (np.asarray(self._BandSolarCorRad[name]['PHOTON']))
        CorTrans = np.asarray(CorRad) / (np.asarray(self._BandSolarCorRad[name]['IRRAD']) * self.Albedo)
        self._BandCorRad[name]['WAVELEN'] = self._BandDN[name]['WAVELEN']
        self._BandCorRad[name]['RAD'] = np.asarray(CorRad)
        self._BandCorRad[name]['PHOTON'] = np.asarray(CorPhoton)
        self._BandCorRad[name]['RAD_NOR'] = np.asarray(CorRad_Nor)
        self._BandCorRad[name]['PHOTON_NOR'] = np.asarray(CorPho_Nor)
        self._BandCorRad[name]['TRANS'] = np.asarray(CorTrans)
        print('>>>>%s: 辐射校正完成!' % name)
        return True

    # 各谱段信噪比
    # self._BandSNR[name]{'WAVELEN'(nm), SNR}
    def Band_SNR(self, name):
        self._BandSNR[name] = pds.DataFrame()
        snr = RC_snr.snr_cal(name, self._BandRad[name]['PHOTON'])
        self._BandSNR[name]['WAVELEN'] = self._BandRad[name]['WAVELEN']
        self._BandSNR[name]['SNR'] = np.asarray(snr)
        # if name == 'B2':
        #     plt.figure(figsize=(12, 5))
        #     plt.plot(self._BandRad[name]['WAVELEN'], self._BandRad[name]['PHOTON'])
        #     plt.figure(figsize=(12, 5))
        #     plt.plot(self._BandRad[name]['WAVELEN'], snr)
        #     plt.title(np.average(snr))
        #     plt.show()
        print('>>>>%s: 谱段SNR计算完成!' % name)
        return True

    # 各谱段SCIATRAN太阳光谱 self._BandIrrad[name],输出到文件 Irradiance\\{}_irradiance.csv'
    def out_BandIrrad(self):
        outfp = self.DataPath + '\\Irradiance'
        if not os.path.exists(outfp):
            os.makedirs(outfp)
        _header = ['WAVELEN[nm]', 'RAD[W/m^2/nm]', 'PHOTON[photons/s/m^2/um]']
        for bName in self.SepcInfo.keys():
            out_filepath = os.path.join(outfp + '\\{}_Irradiance.csv'.format(bName))
            self._BandIrrad[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            if bName != 'B0':
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandIrrad[bName]['WAVELEN'], self._BandIrrad[bName]['IRRAD'], '-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_Irradiance_Rad.png'.format(bName)))
                plt.close('all')

    # 各谱段SCIATRAN仿真大气吸收光谱 self._BandInt[name],输出到文件 Intensity\\{}_intensity.csv'
    def out_BandInt(self):
        outfp = self.DataPath + '\\Intensity'
        if not os.path.exists(outfp):
            os.makedirs(outfp)
        _header = ['WAVELEN[nm]', 'RAD[W/m^2/nm/sr]', 'PHOTON[photons/s/m^2/um/sr]', 'RAD_NOR[1]', 'PHOTON_NOR[1]',
                   'TRANS[1]']
        for bName in self.SepcInfo.keys():
            out_filepath = os.path.join(outfp + '\\{}_Intensity.csv'.format(bName))
            self._BandInt[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            if bName != 'B0':
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandInt[bName]['WAVELEN'], self._BandInt[bName]['RAD'], '.-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_Intensity_Rad.png'.format(bName)))
                plt.close('all')

    # 各谱段仪器卷积光谱 self._BandRad[name],输出到文件 Radiance\\{}_Radiance.csv'
    def out_BandRad(self, type=0):
        outfp = self.DataPath + '\\Radiance\\ILSn_{:.2f}\\{}_{:.5f}'.format(self.ILS_n, self.ILS_type,
                                                                            self.ILS_DiffIndex)
        if type == 1:
            outfp = self.DataPath + '\\Radiance\\ILSn_{:.2f}\\{}_{:.5f}'.format(self.ILS_n, self.ILS_type,
                                                                                self.ILS_DiffIndex)
        if type == 2:
            outfp = self.DataPath + '\\Radiance\\ILSn_{:.2f}\\WLoffset{:.4f}'.format(self.ILS_n,self.WLOffset)
        if type == 3:
            outfp = self.DataPath + '\\Radiance\\ILSn_{:.2f}\\Resoffset{:.3f}'.format(self.ILS_n,self.ResOffset)

        if type == -1:
            outfp = self.DataPath + '\\Radiance'

        if not os.path.exists(outfp):
            os.makedirs(outfp)
        _header = ['WAVELEN[nm]', 'RAD[W/m^2/nm/sr]', 'PHOTON[photons/s/m^2/um/sr]', 'RAD_NOR[1]', 'PHOTON_NOR[1]',
                   'TRANS[1]']
        # _header = ['WAVELEN[nm]', 'IRRAD[W/m^2/nm/sr]', 'PHOTON[photons/s/m^2/um/sr]']
        for bName in self.SepcInfo.keys():
            out_filepath = os.path.join(outfp + '\\{}_Radiance.csv'.format(bName))
            self._BandRad[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            # out_filepath = os.path.join(outfp + '\\{}_SolarRadiance.csv'.format(bName))
            # self._BandSolarRad[bName].to_csv(out_filepath, sep=',', header=True, index=False)
            # print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            if bName in ['B2']:
                # plt.figure(figsize=[7, 5])
                # plt.plot(self._BandRad[bName]['WAVELEN'], self._BandRad[bName]['TRANS'], '.-', linewidth=0.4,
                #          markersize=2)
                # plt.savefig(os.path.join(outfp + '\\{}_Radiance_Trans.png'.format(bName)))
                # plt.close()
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandRad[bName]['WAVELEN'], self._BandRad[bName]['RAD'], '.-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_Radiance_Rad.png'.format(bName)))
                # plt.close()
                # plt.figure(figsize=[7, 5])
                # plt.plot(self._BandSolarRad[bName]['WAVELEN'], self._BandSolarRad[bName]['IRRAD'], '.-', linewidth=0.4,
                #          markersize=2)
                # plt.savefig(os.path.join(outfp + '\\{}_SolarRadiance_Rad.png'.format(bName)))
                plt.close('all')

    # 各谱段DN值 self._BandDN[name],输出到文件 DN\\{}_DN.csv'
    def out_BandDN(self, type=0):
        outfp = self.DataPath + '\\DN\\ILSn_{:.2f}'.format(self.ILS_n)
        if type == -1:
            outfp = self.DataPath + '\\DN'

        if not os.path.exists(outfp):
            os.makedirs(outfp)
        _header = ['WAVELEN[nm]', 'DN']
        for bName in self.SepcInfo.keys():
            out_filepath = os.path.join(outfp + '\\{}_DN.csv'.format(bName))
            self._BandDN[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            out_filepath = os.path.join(outfp + '\\{}_SolarDN.csv'.format(bName))
            self._BandSolarDN[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            if bName == '':
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandDN[bName]['WAVELEN'], self._BandDN[bName]['DN'], '.-', linewidth=0.4, markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_DN.png'.format(bName)))
                plt.close()
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandSolarDN[bName]['WAVELEN'], self._BandSolarDN[bName]['DN'], '.-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_SolarDN.png'.format(bName)))
                plt.close('all')

    # 各谱段辐射校正光谱 self._BandCorRad[name],各自输出到文件 CorRadiance\\{}_CorRadiance.csv'
    def out_BandCorRad(self, type):
        outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\ADQuantify{:.0f}'.format(self.ILS_n, self.ADbit)
        if type == 1:
            outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\Gain1Offset{:.3f}'.format(self.ILS_n,
                                                                                           self.Gain1_OffsetLevel)
        elif type == 2:
            outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\OffsetOffset{:.3f}'.format(self.ILS_n,
                                                                                            self.Offset_OffsetLevel)
        elif type == 3:
            outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\Nonlinear{:.2f}E-11'.format(self.ILS_n, self.Gain2_Rad[
                'B2'] * 1e11)
        elif type == 4:
            outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\DarkDNOffset{:.3f}'.format(self.ILS_n,
                                                                                            self.DarkDN_offset_level)
        elif type == 5:
            outfp = self.DataPath + '\\CorRadiance\\ILSn_{:.2f}\\All_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}'.format(
                self.ILS_n,
                self.Gain1_OffsetLevel,
                self.Offset_OffsetLevel,
                self.Gain2_Rad[
                    'B2'] * 1e11,
                self.DarkDN_offset_level,
                RC_define.Sync_RelCal_OffsetLevel)
        if not os.path.exists(outfp):
            os.makedirs(outfp)
        _header = ['WAVELEN[nm]', 'RAD[W/m^2/nm/sr]', 'PHOTON[photons/s/m^2/um/sr]', 'RAD_NOR[1]', 'PHOTON_NOR[1]',
                   'TRANS[1]']
        for bName in ['B2']:
            out_filepath = os.path.join(outfp + '\\{}_CorRadiance.csv'
                                        .format(bName))
            self._BandCorRad[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            out_filepath = os.path.join(outfp + '\\{}_SolarCorRadiance.csv'
                                        .format(bName))
            self._BandSolarCorRad[bName].to_csv(out_filepath, sep=',', header=True, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))
            if bName == 'B2' and type == 0:
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandCorRad[bName]['WAVELEN'], self._BandCorRad[bName]['TRANS'], '.-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_CorRadiance_Trans.png'.format(bName)))
                plt.close()
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandCorRad[bName]['WAVELEN'], self._BandCorRad[bName]['RAD'], '.-', linewidth=0.4,
                         markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_CorRadiance_Rad.png'.format(bName)))
                plt.close()
                plt.figure(figsize=[7, 5])
                plt.plot(self._BandSolarCorRad[bName]['WAVELEN'], self._BandSolarCorRad[bName]['IRRAD'], '.-',
                         linewidth=0.4, markersize=2)
                plt.savefig(os.path.join(outfp + '\\{}_SolarCorRadiance_Rad.png'.format(bName)))
                plt.close('all')

    # 各谱段信噪比曲线 self._BandSNR[name],输出到文件 SNR\\{}_SNR.csv'
    def out_BandSNR(self, type=0):
        outfp = self.DataPath + '\\SNR\\ILSn_{:.2f}'.format(self.ILS_n)
        if type == -1:
            outfp = self.DataPath + '\\SNR_new'
        if type == 1:
            outfp = self.DataPath + '\\SNR\\Resoffset{:.3f}\\ILSn_{:.2f}'.format(self.ResOffset, self.ILS_n)
        if not os.path.exists(outfp):
            os.makedirs(outfp)
        for bName in self.SepcInfo.keys():
            _header = ['WAVELEN[nm]', 'SNR']
            out_filepath = os.path.join(outfp + '\\{}_SNR.csv'.format(bName))
            self._BandSNR[bName].to_csv(out_filepath, sep=',', header=_header, index=False)
            print('>>>>{}: 输出文件{}.'.format(bName, out_filepath))

            plt.figure(figsize=[7, 5])
            plt.plot(self._BandSNR[bName]['WAVELEN'], self._BandSNR[bName]['SNR'], '.-', linewidth=0.4, markersize=2)
            plt.savefig(os.path.join(outfp + '\\{}_SNR.png'.format(bName)))
            plt.close('all')

    # self._BandIrrad[name]{'WAVELEN'(nm), 'IRRAD'(W/m2/nm), 'PHOTON'(photon/s/m^2/um)}
    def get_BandIrrad(self):
        return self._BandIrrad

    # self._BandInt[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def get_BandInt(self):
        return self._BandInt

    # self._BandILS[name]{'ILS_Type', 'FWHM', 'ILS_N', 'ILS_c', 'ILS_X', 'ILS_Y'}
    def get_BandILS(self):
        return self._BandILS

    # self._BandSolarRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr)}
    def get_BandSolarRad(self):
        return self._BandSolarRad

    # self._BandRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def get_BandRad(self):
        return self._BandRad

    # self._BandSolarDN[name]{'WAVELEN'(nm), 'DN'}
    def get_BandSolarDN(self):
        return self._BandSolarDN

    # self._BandDN[name]{'WAVELEN'(nm), 'DN'}
    def get_BandDN(self):
        return self._BandDN

    # self._BandSolarCorRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr)}
    def get_BandSolarCorRad(self):
        return self._BandSolarCorRad

    # self._BandCorRad[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'RAD_NOR'(1),'PHOTON_NOR'(1),'TRANS'(1)}
    def get_BandCorRad(self):
        return self._BandCorRad

    # self._BandSNR[name]{'WAVELEN'(nm), SNR}
    def get_BandSNR(self):
        return self._BandSNR

    def plt_allband(self):
        # bname_map = {'O2A': 'O2A Band', 'WCO2': 'WCO2 Band', 'SCO2': 'SCO2 Band', 'CH4': 'CH4 Band', }
        bname_map = {'B1': 'B1', 'B2': 'B2', 'B3': 'B3', 'B4': 'B4', }
        fig = plt.figure(figsize=(18, 13))
        fig.suptitle('Simulated Measurement Radiance of GAS-2 (XCO2=410ppm, XCH4=1950ppd, SZA=30, Albedo=0.30)',
                     fontsize=16)
        # fig.supylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=15)
        for name in ['O2A', 'WCO2', 'SCO2']:
            name_id = int(name[1])
            ax0 = plt.subplot2grid((11, 20), ((name_id - 1) * 3, 0), rowspan=2, colspan=6)
            ax0.plot(self._BandIrrad[name]['WAVELEN'], self._BandIrrad[name]['IRRAD'], '-', linewidth=0.4, markersize=2)
            ax0.set_xlabel('Wavelength (nm)', fontsize=9)
            ax0.set_ylabel('(W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=9)
            ax0.set_title('%s' % bname_map[name], fontsize=11)

            ax1 = plt.subplot2grid((11, 20), ((name_id - 1) * 3, 7), rowspan=2, colspan=6)
            ax1.plot(self._BandInt[name]['WAVELEN'], self._BandInt[name]['RAD'], '-', linewidth=0.4, markersize=2)
            ax1.set_xlabel('Wavelength (nm)', fontsize=9)
            ax1.set_ylabel('(W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=9)
            ax1.set_title('%s' % bname_map[name], fontsize=11)

            ax2 = plt.subplot2grid((11, 20), ((name_id - 1) * 3, 14), rowspan=2, colspan=6)
            ax2.plot(self._BandRad[name]['WAVELEN'], self._BandRad[name]['RAD'], '.-', linewidth=0.4, markersize=0.8)
            ax2.set_xlabel('Wavelength (nm)', fontsize=9)
            ax2.set_ylabel('(W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=9)
            ax2.set_title('%s' % bname_map[name], fontsize=11)
        plt.show()

    def plt_band(self, name):
        if not os.path.exists(self.DataPath + "\image\\"):
            os.mkdir(self.DataPath + "\image\\")
        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandIrrad[name]['WAVELEN'], self._BandIrrad[name]['IRRAD'], 'b-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}$)', fontsize=10)
        plt.title('%s Irradiance' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_Irradiance.png')

        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandInt[name]['WAVELEN'], self._BandInt[name]['RAD'], 'b-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=10)
        plt.title('%s Intensity' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_Intensity.png')

        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandRad[name]['WAVELEN'], self._BandRad[name]['RAD'], 'b.-', linewidth=0.5, markersize=2)
        # plt.plot(self._BandRad[name]['WAVELEN'] - 0.07, self._BandRad[name]['RAD'], 'b-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)', fontsize=10)
        plt.title('%s Radiance' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_Radiance.png')

        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandDN[name]['WAVELEN'], self._BandDN[name]['DN'], 'b.-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('DN', fontsize=10)
        plt.title('%s DN' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_DN.png')

        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandRad[name]['WAVELEN'], self._BandRad[name]['TRANS'], 'b.-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Trans(1)', fontsize=10)
        plt.title('%s Trans' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_Trans.png')

        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandRad[name]['WAVELEN'],
                 self._BandRad[name]['TRANS'] / (self._BandRad[name]['TRANS'] - self._BandCorRad[name]['TRANS']), 'r.-',
                 linewidth=0.5, markersize=2)
        # plt.plot(self._BandRad[name]['WAVELEN'], self._BandCorRad[name]['RAD'], 'b.-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Trans (1)', fontsize=10)
        plt.title('%s Cor_Trans' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_CorTrans.png')
        print(np.average(self._BandRad[name]['TRANS']))
        print(np.average((self._BandRad[name]['TRANS'] - self._BandCorRad[name]['TRANS'])))
        print(
            np.average(self._BandRad[name]['TRANS'] / (self._BandRad[name]['TRANS'] - self._BandCorRad[name]['TRANS'])))
        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._BandRad[name]['WAVELEN'], (self._BandRad[name]['TRANS'] - self._BandCorRad[name]['TRANS']),
                 'b.-', linewidth=0.5, markersize=2)
        plt.xlabel('Wavelength (nm)', fontsize=10)
        plt.ylabel('Trans (1)', fontsize=10)
        plt.title('%s Del_Trans' % name, fontsize=12)
        plt.savefig(self.DataPath + "\image\\" + name + '_Trans.png')

        fig = plt.figure(figsize=(16, 6), dpi=100)
        ax1 = plt.subplot2grid((5, 4), (0, 0), rowspan=2, colspan=2)
        ax1.plot(self._BandIrrad[name]['WAVELEN'], self._BandIrrad[name]['PHOTON'], '-', linewidth=0.8, markersize=2)
        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$)')
        # ax1.set_ylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)')
        ax1.set_title('%s Irradiance' % name)

        ax2 = plt.subplot2grid((5, 4), (3, 0), rowspan=2, colspan=2)
        ax2.plot(self._BandInt[name]['WAVELEN'], self._BandInt[name]['PHOTON'], '-', linewidth=0.8, markersize=2)
        ax2.set_xlabel('Wavelength (nm)')
        ax2.set_ylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}\cdot$sr$^{-1}$)')
        # ax2.set_ylabel('Radiance (W$\cdot$m$^{-2}\cdot$nm$^{-1}\cdot$sr$^{-1}$)')
        # ax1.set_ylim(ymin=0, ymax=4*1e20)
        ax2.set_title('%s Intensity' % name)

        ax3 = plt.subplot2grid((5, 4), (3, 2), rowspan=2, colspan=2)
        ax3.plot(self._BandRad[name]['WAVELEN'], self._BandRad[name]['PHOTON'], '.-', linewidth=1, markersize=2)
        ax3.set_xlabel('Wavelength (nm)')
        # ax3.set_ylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}\cdot$sr$^{-1}$)')
        ax3.set_title('%s Radiance' % name)

        ax4 = plt.subplot2grid((5, 4), (0, 2), rowspan=2, colspan=1)
        ax4.plot(self._BandILS[name]['ILS_X'], self._BandILS[name]['ILS_Y'], '.-', linewidth=1, markersize=4)
        ax4.text(0.6, 0.9, 'ILS_N: {:.1f}\nFWHM: {:.3f}\nc: {:.3f}'.format(self._BandILS[name]['ILS_N'][0],
                                                                           self._BandILS[name]['FWHM'][0],
                                                                           self._BandILS[name]['ILS_c'][0]),
                 fontsize=10, transform=ax4.transAxes,
                 color="black", style="oblique", verticalalignment='center', bbox=m_TextBox, ha="left", va="top")
        ax4.set_title('%s ILS' % name)
        plt.show()


# 改变ILS超高斯阶次ILS_n
def change_ILSn(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    ILS_n = [m_obj.ILS_n + 0.04 * i for i in np.arange(-10, 11)]
    for ILSn in ILS_n:
        m_obj.ILS_n = ILSn
        for bName in m_obj.SepcInfo.keys():
            m_obj.Band_ILS(bName, 'Normal')
            m_obj.Band_Rad(bName)
        m_obj.out_BandRad(1)


# 改变ILS线型(顶部凹陷/底部凸起), 通过改变叠加高斯函数峰值改变凹陷/凸起指数
def change_ILSdiff(_intfn, change_type='TopDepress'):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    if change_type == 'TopDepress':
        m_obj.ILS_type = 'TopDepress'
        TopDepress_a = [(0.01 + 0.005) * 2 * i for i in range(1, 16)]
        for a_i in TopDepress_a:
            m_obj.ILS_param['TopDepress'][0] = a_i
            for bName in m_obj.SepcInfo.keys():
                m_obj.Band_ILS(bName, 'TopDepress')
                m_obj.Band_Rad(bName)
            m_obj.out_BandRad(0)
    else:
        m_obj.ILS_type = 'BottomBulge'
        BottomBulge_a = [0.08 + i * 0.01 for i in np.arange(0, 16, 1)]
        for a_i in BottomBulge_a:
            m_obj.ILS_param['BottomBulge'][0] = a_i
            for bName in m_obj.SepcInfo.keys():
                m_obj.Band_ILS(bName, 'BottomBulge')
                m_obj.Band_Rad(bName)
            m_obj.out_BandRad(0)


# 改变辐射定标一阶增益系数误差
def change_Gain1_OffsetLevel(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    Gain1Offset_level = [0.000 + 0.005 * i for i in np.arange(-14, 16, 2)]
    for offset in Gain1Offset_level:
        m_obj.Gain1_OffsetLevel = offset
        for bName in ['B2']:
            m_obj.Band_Gain(bName)
            m_obj.Band_CorRad(bName)
        m_obj.out_BandCorRad(1)


# 改变辐射定标偏置系数误差
def change_Offset_OffsetLevel(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    # Offset_OffsetLevel = [0.00 + 0.05 * i for i in np.arange(-10, 11)]
    Offset_OffsetLevel = [0.00 + 0.1 * i for i in np.arange(-8, 9, 1)]
    for offset in Offset_OffsetLevel:
        m_obj.Offset_OffsetLevel = offset
        for bName in ['B2']:
            m_obj.Band_Gain(bName)
            m_obj.Band_CorRad(bName)
        m_obj.out_BandCorRad(2)


# 改变暗背景测量(观测时的暗背景去除)系统误差水平
def change_darkoffset(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    DarkOffset_level = [0.000 + 0.001 * i for i in np.arange(-10, 11)]
    for offset in DarkOffset_level:
        m_obj.DarkDN_offset_level = offset
        for bName in ['B2']:
            m_obj.Band_CorRad(bName)
        m_obj.out_BandCorRad(4)


# 增加辐射定标系数非线性度测量误差(二阶增益系数)
def change_gain2(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    Gain2 = [1e-12 * i/2 for i in np.arange(-10, 11, 1)]
    for _gain2 in Gain2:
        m_obj.Gain2_Rad['B2'] = _gain2
        for bName in ['B2']:
            m_obj.Band_CorRad(bName)
        m_obj.out_BandCorRad(3)


# 改变整体波长偏移量
def change_WLOffset(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    WLOffset = [0.002 * i for i in np.arange(-8, 9)]
    for wl_offset in WLOffset:
        if wl_offset == 0:
            continue
        m_obj.WLOffset = wl_offset
        for bName in m_obj.SepcInfo.keys():
            m_obj.Band_Rad(bName)
        m_obj.out_BandRad(2)


# 改变光谱分辨率
def change_ResOffset(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    ResOffset = [0.001 * i for i in np.arange(-5, 16)]
    for res_offset in ResOffset:
        if res_offset == 0:
            continue
        m_obj.ResOffset = res_offset
        for bName in m_obj.SepcInfo.keys():
            m_obj.Band_ILS(bName, 'Normal')
            m_obj.Band_Rad(bName)
            m_obj.Band_SNR(bName)
        # m_obj.out_BandRad(3)
        m_obj.out_BandSNR(1)


# 综合增加各类辐射定标不确定度
def change_all(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    Gain1Offset_level = RC_define.Sync_Gain1Offset_level  # 绝对辐射定标精度 5%
    Offset_OffsetLevel = RC_define.Sync_Offset_OffsetLevel  # 正向影响CorRad    25%
    DarkOffset_level = RC_define.Sync_DarkOffset_level  # 正向影响CorRad    3%
    Gain2 = RC_define.Sync_Gain2  # 负向影响CorRad    0.15*1e-11

    m_obj.Gain1_OffsetLevel = Gain1Offset_level
    m_obj.Offset_OffsetLevel = Offset_OffsetLevel
    m_obj.Gain2_Rad['B2'] = Gain2
    m_obj.DarkDN_offset_level = DarkOffset_level
    for bName in ['B2']:
        m_obj.Band_Gain(bName)
        m_obj.Band_CorRad(bName)
    m_obj.out_BandCorRad(5)


def out_AllFiles(_intfn):
    m_obj = GAS2(_intfn)
    # m_obj.Param_Typical()
    m_obj.out_BandIrrad()
    m_obj.out_BandInt()
    m_obj.out_BandRad()
    m_obj.out_BandSNR()
    m_obj.out_BandDN()
    m_obj.out_BandCorRad(0)


if __name__ == '__main__':
    m_offset_type = -10
    SZA_l = [10, 20, 30, 40, 50, 60, 70, 80]
    Albedo_l = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


    # rootfp = RC_define.RootPath+'XCO{}\\'.format('422.1885')
    # rootfp = RC_define.RootPath+'XCO{}\\'.format('0.0000')

    # rootfp = RC_define.RootPath + 'XCO{}\\'.format(RC_define.CarbonRegionT[RC_define.RegionType]['TXCO2'])
    rootfp = RC_define.RootPath + 'XCO{}\\'.format('428.9500')  # 420.6322 428.9500
    path = os.listdir(rootfp)
    if m_offset_type == 0:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_darkoffset(intfp)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 4:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_ILSn(intfp)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 5:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_ILSdiff(intfp, 'BottomBulge')

            # RC_ESNR.ESNR_main(m_offset_type)
        # for m_SZA in SZA_l:
        #     for m_Albedo in Albedo_l:
        #         RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 6:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_ILSdiff(intfp, 'TopDepress')
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 1:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_gain2(intfp)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 3:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_Gain1_OffsetLevel(intfp)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 2:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_Offset_OffsetLevel(intfp)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 7:
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_ESNR.ESNR_main(m_offset_type)
        for m_SZA in SZA_l:
            for m_Albedo in Albedo_l:
                RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 8:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_WLOffset(intfp)
        # for m_SZA in SZA_l:
        #     for m_Albedo in Albedo_l:
        #         RC_ESNR.ESNR_main(m_offset_type)
        # for m_SZA in SZA_l:
        #     for m_Albedo in Albedo_l:f
        #         RC_xco2.XCO2_main(m_offset_type)

    elif m_offset_type == 9:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            change_ResOffset(intfp)

    else:
        for dir_name in path:
            if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
                continue
            intfp = os.path.join(rootfp, dir_name)
            SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
            Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
            RC_define.SZA = SZA / 180 * RC_define.PI
            RC_define.Albedo = Albedo
            out_AllFiles(intfp)
            # change_all(intfp)

    """
    RC_define.RegionType = 'Sink'
    RC_define.RootPath = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\SZA_Albedo_final\\{}\\'.format(
        RC_define.RegionType)
    rootfp = RC_define.RootPath + 'XCO{}\\'.format(RC_define.CarbonRegionT[RC_define.RegionType]['TXCO2'])
    path = os.listdir(rootfp)
    for dir_name in path:
        if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
            continue
        intfp = os.path.join(rootfp, dir_name)
        SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
        Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
        RC_define.SZA = SZA / 180 * RC_define.PI
        RC_define.Albedo = Albedo

        # out_AllFiles(intfp)
        change_Offset_OffsetLevel(intfp)
        change_ILSn(intfp)
        change_darkoffset(intfp)
        # change_ILSdiff(intfp,'BottomBulge')
        # change_Gain1_OffsetLevel(intfp)
        # change_gain2(intfp)

    RC_define.RegionType = 'Neutral'
    RC_define.RootPath = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\SZA_Albedo_final\\{}\\'.format(
        RC_define.RegionType)
    rootfp = RC_define.RootPath + 'XCO{}\\'.format(RC_define.CarbonRegionT[RC_define.RegionType]['TXCO2'])
    path = os.listdir(rootfp)
    for dir_name in path:
        if (not os.path.isdir(os.path.join(rootfp, dir_name))) or (not re.findall(r'SZA(.*?)_', dir_name)):
            continue
        intfp = os.path.join(rootfp, dir_name)
        SZA = float(str(re.findall(r'SZA(.*?)_', dir_name)[0]))
        Albedo = float(dir_name[dir_name.find('Albedo') + 6:])
        RC_define.SZA = SZA / 180 * RC_define.PI
        RC_define.Albedo = Albedo

        # out_AllFiles(intfp)
        change_Offset_OffsetLevel(intfp)
        change_ILSn(intfp)
        change_darkoffset(intfp)
        # change_ILSdiff(intfp,'BottomBulge')
        change_Gain1_OffsetLevel(intfp)
        # change_gain2(intfp)
    """
    # m_sza=60
    # m_albedo=0.05
    # intfp = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\SZA_Albedo_test0121\H2O_Scal0.5\SZA60_Albedo0.05'
    # RC_define.SZA = m_sza / 180 * RC_define.PI
    # RC_define.Albedo = m_albedo
    # obj = GAS2(intfp,1)
    # obj.out_BandIrrad()
    # obj.out_BandInt()
    # obj.out_BandRad(-1)

    # obj.plt_band('B1')
    # obj.plt_band('B2')
    # obj.plt_band('B3')
    # obj.plt_band('B4')
