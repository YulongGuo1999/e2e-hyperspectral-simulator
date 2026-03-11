import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_define

H = RC_define.H
C = RC_define.H


class Weight:
    SepcInfo = RC_define.InstruInfo
    SolaWL_Del = RC_define.SolaWL_Del
    SciaSpecInfo = RC_define.SciaSpecInfo
    # SolaWL_Res = RC_define.SolaWL_Res
    SZA = RC_define.SZA
    Albedo = RC_define.Albedo

    # 气溶胶、瑞利散射等所产生权重函数为正值, 使透过率函数部分大于1
    # 部分权重函数(如瑞利散射等)与 CO2廓线有关, 即CO2吸收峰深度不仅受CO2廓线影响
    # WF_Type = ['aer-dens', 'aer-ext', 'aer-sca', 'ch4', 'co', 'co2', 'h2o', 'n2o', 'o2', 'o3', 'ray', 'temp']
    # WF_Type = ['aer-ext', 'aer-sca', 'ch4', 'co2', 'h2o', 'ray', 'temp']
    WF_Type = ['co2']

    # WF_Type = ['co2']
    # 权重函数表示该因子在当前状态下，对于总辐射量的影响的偏导数，利用相对辐射权重函数，可以计算该因子变化某比例后，其对总辐射量的影响量
    def __init__(self, Filepath, levels):
        self.Levels = levels
        self.WF_Filepath = Filepath
        # 构建 self._BandIrrad, self._BandInt
        intfn = os.path.join(self.WF_Filepath, 'intensity.dat')
        irradfn = os.path.join(self.WF_Filepath, 'irradiance.dat')
        self._frmInt = pds.read_table(intfn, sep='\s+', skiprows=3, header=None, encoding='utf-8')
        self._frmInt['WAVELEN'] = self._frmInt[0]
        self._frmInt['RAD'] = self._frmInt[1]
        self._frmIrrad = pds.read_table(irradfn, sep='\s+', skiprows=2, header=None, encoding='utf-8')
        self._frmIrrad['WAVELEN'] = self._frmIrrad[0]
        self._frmIrrad['IRRAD'] = self._frmIrrad[1]
        self._BandIrrad = {}  # self._BandIrrad[BandName]['WAVELEN', 'IRRAD', 'PHOTON']
        self._BandInt = {}  # self._BandInt[BandName]['WAVELEN', 'RAD', 'PHOTON', 'TRANS']
        for bName in self.SepcInfo.keys():
            self.Band_Irrad(bName)
            self.Band_Int(bName)
        # 构建 self._BandWF, self._BandWFSum
        self._BandWF = {'B1': {}, 'B2': {}, 'B3': {}}  # self._BandWF[BandName][WF_Type][Level]['WAVELEN', 'WF']
        self._BandWFSum = {'B1': {}, 'B2': {}, 'B3': {}}  # self._BandWFSum[BandName][WF_Type]['WAVELEN', 'WF']
        for wftype in self.WF_Type:
            self.Band_WF(wftype)
            self.Band_WFSum(wftype)
        # 构建 self._BandWFSumALL, self._BandWFSumOthers
        self._BandWFSumAll = {}  # self._BandWFSumAll[BandName]['WAVELEN', 'WF'], Sum(self._BandWFSum[BandName][WF_Type])
        self._BandWFSumOthers = {}  # self._BandWFSumOthers[BandName]['WAVELEN', 'WF'], SumOthers(self._BandWFSum[BandName][WF_Type])
        for bName in self.SepcInfo.keys():
            self.Band_WFSumAll(bName)

    # irradiance.dat提取四谱段太阳光谱 self._BandIrrad[name]{'WAVELEN'(nm), 'IRRAD'(W/m2/nm), 'PHOTON'(photon/s/m^2/um)}
    def Band_Irrad(self, name):
        self._BandIrrad[name] = pds.DataFrame()
        self._BandIrrad[name]['WAVELEN'] = self._frmIrrad['WAVELEN'][
            (self._frmIrrad['WAVELEN'] + self.SolaWL_Del > self.SepcInfo[name][0]) & (
                    self._frmIrrad['WAVELEN'] - self.SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandIrrad[name]['IRRAD'] = self._frmIrrad['IRRAD'][
            (self._frmIrrad['WAVELEN'] + self.SolaWL_Del > self.SepcInfo[name][0]) & (
                    self._frmIrrad['WAVELEN'] - self.SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandIrrad[name]['PHOTON'] = self._BandIrrad[name]['IRRAD'] / (
                H * C / self._BandIrrad[name]['WAVELEN'] * 1E9) * 1E3
        print('>>>>%s: SCIATRAN 太阳光谱irradiance.dat 解包完成!' % name)
        return True

    # intensity.dat提取四谱段仿真光谱 self._BandInt[name]{'WAVELEN'(nm),'RAD'(W/m2/nm/sr),'PHOTON'(photon/s/m^2/um/sr),'TRANS'}
    def Band_Int(self, name):
        SolaWL_Del = 1
        self._BandInt[name] = pds.DataFrame()
        self._BandInt[name]['WAVELEN'] = self._frmInt['WAVELEN'][
            (self._frmInt['WAVELEN'] + SolaWL_Del > self.SepcInfo[name][0]) & (
                    self._frmInt['WAVELEN'] - SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandInt[name]['RAD'] = self._frmInt['RAD'][
            (self._frmInt['WAVELEN'] + SolaWL_Del > self.SepcInfo[name][0]) & (
                    self._frmInt['WAVELEN'] - SolaWL_Del < self.SepcInfo[name][1])].values
        self._BandInt[name]['PHOTON'] = self._BandInt[name]['RAD'] / (
                H * C / self._BandInt[name]['WAVELEN'] * 1E9) * 1E3
        self._BandInt[name]['TRANS'] = self._BandInt[name]['PHOTON'] / \
                                       (self._BandIrrad[name]['PHOTON'] / math.pi * math.cos(
                                           self.SZA) * self.Albedo)  # 透过率计算
        print('>>>>%s: SCIATRAN 仿真大气吸收光谱intensity.dat 解包完成!' % name)
        return True

    def Band_WF(self, _wftype):
        wffn = os.path.join(self.WF_Filepath, 'wf_%s.dat' % _wftype)
        wf = pds.read_table(wffn, sep='\s+', skiprows=7, header=None, encoding='utf-8', dtype=float)
        wfO2A_t = []
        wfWCO2_t = []
        wfSCO2_t = []
        key0 = list(self.SepcInfo.keys())[0]
        key1 = list(self.SepcInfo.keys())[1]
        key2 = list(self.SepcInfo.keys())[2]
        point1 = int((self.SepcInfo[key0][1] - self.SepcInfo[key0][0] + self.SolaWL_Del * 2) / self.SciaSpecInfo[key0][2]) + 1
        point2 = int((self.SepcInfo[key1][1] - self.SepcInfo[key1][0] + self.SolaWL_Del * 2) / self.SciaSpecInfo[key1][2]) + 1
        point3 = int((self.SepcInfo[key2][1] - self.SepcInfo[key2][0] + self.SolaWL_Del * 2) / self.SciaSpecInfo[key2][2]) + 1
        points = point1 + point2 + point3
        for i in range(self.Levels):
            point_i = i * points
            df_O2A = pds.DataFrame()
            df_O2A['WAVELEN'] = wf[0].values[point_i: point_i + point1]
            df_O2A['WF'] = wf[1].values[point_i: point_i + point1]
            df_WCO2 = pds.DataFrame()
            df_WCO2['WAVELEN'] = wf[0].values[point_i + point1: point_i + point1 + point2]
            df_WCO2['WF'] = wf[1].values[point_i + point1: point_i + point1 + point2]
            df_SCO2 = pds.DataFrame()
            df_SCO2['WAVELEN'] = wf[0].values[point_i + point1 + point2: point_i + point1 + point2 + +point3]
            df_SCO2['WF'] = wf[1].values[point_i + point1 + point2: point_i + point1 + point2 + +point3]
            wfO2A_t.append(df_O2A)
            wfWCO2_t.append(df_WCO2)
            wfSCO2_t.append(df_SCO2)
        self._BandWF['B1'][_wftype] = wfO2A_t
        self._BandWF['B2'][_wftype] = wfWCO2_t
        self._BandWF['B3'][_wftype] = wfSCO2_t
        print('>>>>B1, B2, B3: SCIATRAN 权重函数wl_%s.dat 解包完成!' % _wftype)

    def Band_WFSum(self, _wftype):
        df_O2ASum = pds.DataFrame()
        df_WCO2Sum = pds.DataFrame()
        df_SCO2Sum = pds.DataFrame()
        df_O2ASum['WAVELEN'] = self._BandWF['B1'][_wftype][0]['WAVELEN']
        df_O2ASum['WF'] = np.zeros(len(df_O2ASum['WAVELEN']))
        df_WCO2Sum['WAVELEN'] = self._BandWF['B2'][_wftype][0]['WAVELEN']
        df_WCO2Sum['WF'] = np.zeros(len(df_WCO2Sum['WAVELEN']))
        df_SCO2Sum['WAVELEN'] = self._BandWF['B3'][_wftype][0]['WAVELEN']
        df_SCO2Sum['WF'] = np.zeros(len(df_SCO2Sum['WAVELEN']))
        for _i in range(self.Levels):
            df_O2ASum['WF'] = df_O2ASum['WF'] + self._BandWF['B1'][_wftype][_i]['WF']
            df_WCO2Sum['WF'] = df_WCO2Sum['WF'] + self._BandWF['B2'][_wftype][_i]['WF']
            df_SCO2Sum['WF'] = df_SCO2Sum['WF'] + self._BandWF['B3'][_wftype][_i]['WF']
        self._BandWFSum['B1'][_wftype] = df_O2ASum
        self._BandWFSum['B2'][_wftype] = df_WCO2Sum
        self._BandWFSum['B3'][_wftype] = df_SCO2Sum

    def Band_WFSumAll(self, _bname):
        df_wfSumAll = pds.DataFrame()
        df_wfSumAll['WAVELEN'] = self._BandWFSum[_bname][self.WF_Type[0]]['WAVELEN']
        df_wfSumAll['WF'] = np.zeros(len(self._BandWFSum[_bname][self.WF_Type[0]]['WAVELEN']))
        for wftype in self.WF_Type:
            df_wfSumAll['WF'] = df_wfSumAll['WF'] + self._BandWFSum[_bname][wftype]['WF']
        self._BandWFSumAll[_bname] = df_wfSumAll
        df_wfSumOthers = pds.DataFrame()
        df_wfSumOthers['WAVELEN'] = self._BandWFSum[_bname][self.WF_Type[0]]['WAVELEN']
        df_wfSumOthers['WF'] = self._BandInt[_bname]['TRANS'] - (1 + df_wfSumAll['WF'])
        self._BandWFSumOthers[_bname] = df_wfSumOthers

    @property
    def get_BandWFSum(self):
        return self._BandWFSum

    def plt_wf(self, bName='B2'):
        plt.figure(figsize=(16, 8))
        for wftype in list(set(self.WF_Type) - {'ch4', 'ray'}):
            plt.plot(self._BandWFSum[bName][wftype]['WAVELEN'], self._BandWFSum[bName][wftype]['WF'], linewidth=0.6,
                     label=wftype)
        plt.legend()
        plt.figure(figsize=(6, 4))
        plt.title('_BandWFSumAll')
        plt.plot(self._BandWFSumAll[bName]['WAVELEN'], self._BandWFSumAll[bName]['WF'], linewidth=0.6)
        plt.figure(figsize=(6, 4))
        plt.title('_BandWFSumOthers')
        plt.plot(self._BandWFSumOthers[bName]['WAVELEN'], self._BandWFSumOthers[bName]['WF'], linewidth=0.6)
        plt.figure(figsize=(6, 4))
        plt.title('TRANS')
        plt.plot(self._BandInt[bName]['WAVELEN'], self._BandInt[bName]['TRANS'], 'b-', linewidth=0.6)
        # plt.plot(self._BandWFSumAll[bName]['WAVELEN'],self._BandWFSumAll[bName]['WF']+1,'r-',linewidth=0.6)
        plt.show()
