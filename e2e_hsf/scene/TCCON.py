import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_math

area = 'HeFei'
class TCCON:
    TCCONFilePath = "E:\RC_PY\Data\TCCON\%s\\"%area
    _Dim = {}
    _Var = {}
    PreWigth = []

    def __init__(self, _tmid=None):

        if _tmid is None:
            self.TimeID = 1494  # 52677  # 2023-08-01 11:20:00
        else:
            self.TimeID = _tmid
        # self._VarName = ['ak_pressure', 'ak_xch4', 'ak_xco2', 'ak_xh2o', 'ak_xo2', 'prior_ch4', 'prior_co2',
        #                  'prior_h2o', 'prior_o2', 'prior_n2o', 'prior_co', 'prior_pressure', 'prior_temperature',
        #                  'prior_density', 'xco2','integration_operator', 'prior_gravity']
        self._VarName = ['ak_pressure', 'prior_ch4', 'prior_co2', 'prior_h2o', 'prior_o2', 'prior_n2o', 'prior_co',
                         'prior_pressure', 'prior_temperature', 'xco2', 'integration_operator']
        print(">>>>> TCCON类对象构建 TimeID={}...".format(self.TimeID))
        self.TCCON_ReadDim()
        self.VarMap = {}
        self.TCCON_ReadVar()
        self.TCCON_GetVar(self.TimeID)
        # self.PreWeight_Cal()

    # 读取维度信息 self._Dim{'time', 'UTC_time', 'ak_altitude', 'prior_altitude'}
    def TCCON_ReadDim(self):
        self._Dim['time'] = pds.DataFrame()
        self._Dim['UTC_time'] = pds.DataFrame()
        self._Dim['ak_altitude'] = pds.DataFrame()
        self._Dim['prior_altitude'] = pds.DataFrame()
        self._Dim['time'] = \
            pds.read_table(self.TCCONFilePath + "Variable\\time.csv", sep=',', skiprows=0, header=None).values[0][:-1]
        utc_time = []
        for _timems in self._Dim['time']:
            UTCStyleTime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(_timems)))
            utc_time.append(UTCStyleTime)
            # utc_time.append(datetime.datetime.strptime(UTCStyleTime, "%Y-%m-%d %H:%M:%S"))
        self._Dim['UTC_time'] = np.asarray(utc_time)
        self._Dim['ak_altitude'] = \
            pds.read_table(self.TCCONFilePath + "Variable\\ak_altitude.csv", sep=',', skiprows=0, header=None).values[
                0][:-1]
        self._Dim['prior_altitude'] = \
            pds.read_table(self.TCCONFilePath + "Variable\\prior_altitude.csv", sep=',', skiprows=0,
                           header=None).values[0][:-1]
        print('>>>>>TCCON: 维度变量读取完成!')
        return True

    # 读取变量信息 self._Var{ for _name in self._VarName }
    def TCCON_ReadVar(self):
        for _name in self._VarName:
            _df = pds.read_table(self.TCCONFilePath + "Variable\\" + _name + ".csv", sep=',', skiprows=0, header=None)
            if _name in ['ak_pressure']:
                self.VarMap[_name] = _df.values[0]
            elif _name in ['xco2']:
                self.VarMap[_name] = _df.values[0]
            else:
                self.VarMap[_name] = _df.values
            print('>>>>>TCCON: {}变量读取完成!'.format(_name))
        print('>>>>>TCCON: 变量读取完成! ')
        return True

    def TCCON_GetVar(self, _timeID):
        for _name in self._VarName:
            self._Var[_name] = pds.DataFrame()
            if _name in ['ak_pressure']:
                self._Var[_name] = self.VarMap[_name][:-1]
            elif _name in ['xco2']:
                self._Var[_name] = self.VarMap[_name][_timeID]
            else:
                self._Var[_name] = self.VarMap[_name][_timeID][:-1]
            print('>>>>>TCCON: {}变量获取完成!'.format(_name))
        print('>>>>>TCCON: 变量获取完成! (UTC_time: {})'.format(self._Dim['UTC_time'][_timeID]))
        self.TCCON_VarCor()
        return True

    # 变量单位换算 && 湿空气VMR->干空气VMR
    def TCCON_VarCor(self):
        # 大气压 (atm)->大气压 (hpa)
        self._Var['prior_pressure'] = self._Var['prior_pressure'] * 1013.25
        # H2O湿空气 VMR(%)->干空气 VMR(ppm)
        self._Var['prior_h2o'] = self._Var['prior_h2o'] * 1e6
        self._Var['prior_h2o_dry'] = pds.DataFrame()
        self._Var['prior_h2o_dry'] = self._Var['prior_h2o'] / (1 - self._Var['prior_h2o'] / 1e6)
        # O2湿空气 VMR(%)->干空气 VMR(ppm)
        self._Var['prior_o2'] = self._Var['prior_o2'] * 1e6
        self._Var['prior_o2_dry'] = pds.DataFrame()
        self._Var['prior_o2_dry'] = self._Var['prior_o2'] / (1 - self._Var['prior_h2o'] / 1e6)
        # CO2湿空气 VMR(ppm)->干空气 VMR(ppm)
        self._Var['prior_co2_dry'] = pds.DataFrame()
        self._Var['prior_co2_dry'] = self._Var['prior_co2'] / (1 - self._Var['prior_h2o'] / 1e6)
        # CH4湿空气 VMR(ppb)->干空气 VMR(ppm)
        self._Var['prior_ch4'] = self._Var['prior_ch4'] / 1e3
        self._Var['prior_ch4_dry'] = pds.DataFrame()
        self._Var['prior_ch4_dry'] = self._Var['prior_ch4'] / (1 - self._Var['prior_h2o'] / 1e6)
        # N2O湿空气 VMR(ppb)->干空气 VMR(ppm)
        self._Var['prior_n2o'] = self._Var['prior_n2o'] / 1e3
        self._Var['prior_n2o_dry'] = pds.DataFrame()
        self._Var['prior_n2o_dry'] = self._Var['prior_n2o'] / (1 - self._Var['prior_h2o'] / 1e6)
        # CO湿空气 VMR(ppb)->干空气 VMR(ppm)
        self._Var['prior_co'] = self._Var['prior_co'] / 1e3
        self._Var['prior_co_dry'] = pds.DataFrame()
        self._Var['prior_co_dry'] = self._Var['prior_co'] / (1 - self._Var['prior_h2o'] / 1e6)
        print(
            '>>>>>TCCON: 变量校正完成! (prior_pressure, prior_h2o, prior_o2, prior_co2, prior_ch4, prior_n2o, prior_co)')

    # 获取time维度指定时间下标ID
    def find_TimeID(self):
        print(">>>>>TCCON.find_TimeID: Max UTC_time:{}, TimeID:{}".format(obj._Dim['UTC_time'][-1],
                                                                          len(self._Dim['UTC_time']) - 1))
        # for i in range(len(self._Dim['UTC_time'])):
        #     if obj._Dim['UTC_time'][i][0:4] == "2022":
        #         print(">>>>>TCCON.find_TimeID: UTC_time:{}, TimeID:{}".format(obj._Dim['UTC_time'][i], i))
        return len(self._Dim['UTC_time']) - 1

    # 压力权重函数计算 (OCO-2方法)
    def PreWeight_Cal(self):
        h_temp = np.ones(len(self._Var['prior_pressure']))
        P_sur = self._Var['prior_pressure'][0]
        P_pro = self._Var['prior_pressure']
        for i in range(0, len(P_pro)):
            if i == 0:
                p1 = P_pro[i]
                p2 = P_pro[i + 1]
                k1 = (p2 - p1) / math.log(p2 / p1, math.e)
                h_temp[i] = abs(-p1 + k1) / P_sur
            elif i == len(P_pro) - 1:
                p0 = P_pro[i - 1]
                p1 = P_pro[i]
                k2 = (p1 - p0) / math.log(p1 / p0, math.e)
                h_temp[i] = abs(p1 - k2) / P_sur
            else:
                p0 = P_pro[i - 1]
                p1 = P_pro[i]
                p2 = P_pro[i + 1]
                k1 = (p2 - p1) / math.log(p2 / p1, math.e)
                k2 = (p1 - p0) / math.log(p1 / p0, math.e)
                h_temp[i] = abs((-p1 + k1) + (p1 - k2)) / P_sur
        self.PreWigth = h_temp

    # 输出廓线数据到文件 self.TCCONFilePath+'_Profile_'+self.TimeID+'.dat'
    def out_PROFILE(self):
        _df = pds.DataFrame()
        _df['No'] = np.arange(len(self._Dim['prior_altitude']), 0, -1)
        _df['Altitude[km]'] = self._Dim['prior_altitude'][::-1]
        _df['Pressure[hPa]'] = self._Var['prior_pressure'][::-1]
        _df['Temperature[K]'] = self._Var['prior_temperature'][::-1]
        _df['O2_VMR[ppm]'] = self._Var['prior_o2_dry'][::-1]
        _df['H2O_VMR[ppm]'] = self._Var['prior_h2o_dry'][::-1]
        _df['CO2_VMR[ppm]'] = self._Var['prior_co2_dry'][::-1]
        _df['N2O_VMR[ppm]'] = self._Var['prior_n2o_dry'][::-1]
        _df['CO_VMR[ppm]'] = self._Var['prior_co_dry'][::-1]
        _df['CH4_VMR[ppm]'] = self._Var['prior_ch4_dry'][::-1]
        _df.to_csv(self.TCCONFilePath + 'Profile_{}.dat'.format(self.TimeID), sep='\t', header=True, index=False,
                   na_rep='',
                   float_format='%.6f')

    def plt_Profile(self):
        fig = plt.figure(figsize=(10, 8))
        fig.suptitle('TCCON: HeFei\nUTC time:%s' % self._Dim['UTC_time'][self.TimeID], fontsize=13)
        ax1 = plt.subplot2grid((7, 7), (0, 0), rowspan=3, colspan=3)
        ax1.plot(self._Var['prior_pressure'], self._Dim['ak_altitude'], '-')
        ax1.set_xlabel('Pressure (hPa)')
        ax1.set_ylabel('Altitude (km)')
        ax1.set_title('Pressure Profile')
        ax2 = plt.subplot2grid((7, 7), (4, 0), rowspan=3, colspan=3)
        ax2.plot(self._Var['prior_h2o_dry'], self._Dim['ak_altitude'], '-')
        ax2.set_xlabel('H2O_VMR (ppm)')
        ax2.set_ylabel('Altitude (km)')
        ax2.set_title('H2O_VMR Profile')
        ax3 = plt.subplot2grid((7, 7), (0, 4), rowspan=3, colspan=3)
        ax3.plot(self._Var['prior_temperature'], self._Dim['ak_altitude'], '-')
        ax3.set_xlabel('Temperature (K)')
        ax3.set_ylabel('Altitude (km)')
        ax3.set_title('Temperature Profile')
        ax4 = plt.subplot2grid((7, 7), (4, 4), rowspan=3, colspan=3)
        ax4.plot(self._Var['prior_co2_dry'], self._Dim['ak_altitude'], '^-', linewidth=0.8, markersize=5)
        ax4.set_xlabel('CO2_VMR (ppm)')
        ax4.set_ylabel('Altitude (km)')
        ax4.set_title('CO2_VMR Profile')
        plt.show()


if __name__ == '__main__':
    """
    obj0 = TCCON()
    # obj.find_TimeID()
    # obj.plt_Profile()
    # obj.out_PROFILE()
    fig0 = plt.figure(figsize=[10, 8])
    ax0 = fig0.subplots()
    fig1 = plt.figure(figsize=[10, 8])
    ax1 = fig1.subplots()
    fig2 = plt.figure(figsize=[10, 8])
    ax2 = fig2.subplots()

    co2_sum = np.zeros(len(obj0._Dim['prior_altitude']))
    for _time in [47265 + 2000*i for i in np.arange(1, 5, 1)]:
        obj = TCCON(_time)
        co2_sum = co2_sum+obj._Var['prior_co2_dry']
        ax0.plot(obj._Var['prior_co2_dry'], obj._Dim['prior_altitude'], '-', linewidth=0.6, markersize=5)
        ax0.set_xlabel('CO2_VMR (ppm)')
        ax0.set_ylabel('Altitude (km)')
        ax0.set_title('CO2_VMR Profile')
        ax1.plot(obj._Var['prior_h2o_dry'], obj._Dim['prior_altitude'], '-')
        ax1.set_xlabel('H2O_VMR (ppm)')
        ax1.set_ylabel('Altitude (km)')
        ax1.set_title('H2O_VMR Profile')
        ax2.plot(obj._Var['prior_temperature'], obj._Dim['prior_altitude'], '-')
        ax2.set_xlabel('Temperature (K)')
        ax2.set_ylabel('Altitude (km)')
        ax2.set_title('Temperature Profile')
    ax0.plot(co2_sum/4, obj0._Dim['prior_altitude'],'.-',linewidth=1.5, markersize=5)
    plt.show()
    """

    # plt.figure(figsize=[5, 4])
    # plt.plot(obj._Var['prior_h2o_dry'], obj._Dim['prior_altitude'], '-')
    # plt.xlabel('H2O_VMR (ppm)')
    # plt.ylabel('Altitude (km)')
    # plt.title('H2O_VMR Profile')
    #
    # plt.figure(figsize=[5, 4])
    # plt.plot(obj._Var['prior_temperature'], obj._Dim['prior_altitude'], '-')
    # plt.xlabel('Temperature (K)')
    # plt.ylabel('Altitude (km)')
    # plt.title('Temperature Profile')
    obj = TCCON()
    max_time = obj.find_TimeID()

    al = [0, 2, 7,8, 12, 16,17,22,30]
    al_id = [RC_math.find_closest(obj._Dim['prior_altitude'], zkm) for zkm in [0, 2, 7,8, 12, 16,17,22,30]]
    co2_dry_aver = np.zeros(len(obj._Var['prior_co2_dry']))
    plt.figure(figsize=[14, 10])
    seg = 800
    num = 15
    for _time in [max_time-1 - seg * i for i in np.arange(0, num, 1)]:
        obj.TCCON_GetVar(_time)
        co2_dry_aver = co2_dry_aver + obj._Var['prior_co2_dry']
        plt.plot(obj._Var['prior_co2_dry'], obj._Dim['prior_altitude'], '.-', linewidth=0.8, markersize=5,
                 label=obj._Dim['UTC_time'][_time])
        plt.xlabel('CO2_VMR (ppm)')
        plt.ylabel('Altitude (km)')
        plt.title('{} CO2_VMR Profile\n{}~{}'.format(area, obj._Dim['UTC_time'][max_time-1],obj._Dim['UTC_time'][max_time-1-(num-1)*seg]))
        plt.legend()
    # plt.savefig(r'E:\RC_PY\Data\TCCON\Figure\Typical\\{}_stat.png'.format(area))
    plt.figure(figsize=[10, 7])
    co2_dry_aver = co2_dry_aver / num
    plt.plot(co2_dry_aver, obj._Dim['prior_altitude'], '.-', linewidth=0.8, markersize=5)
    for (i,id) in zip(range(len(al_id)),al_id):
        plt.plot(co2_dry_aver[id], obj._Dim['prior_altitude'][id], 'rx', markersize=8)
        plt.text(co2_dry_aver[id]+0.1, obj._Dim['prior_altitude'][id],al[i],fontsize=12)
    plt.xlabel('CO2_VMR (ppm)')
    plt.ylabel('Altitude (km)')
    plt.title('{} CO2_VMR Aver Profile'.format(area))
    # plt.savefig(r'E:\RC_PY\Data\TCCON\Figure\Typical\\{}_aver.png'.format(area))
    # plt.legend()
    plt.show()

    # plt.figure(figsize=[5, 4])
    # plt.plot(obj.PreWigth, obj._Dim['prior_altitude'], 'x-', color='orange')
    # plt.xlabel('Pressure Weight')
    # plt.ylabel('Altitude (km)')
    # # plt.plot(obj.TCCON_PreWigth, obj._Dim['ak_altitude'], 'x-')
    # plt.plot(obj._Var['integration_operator'], obj._Dim['ak_altitude'], 'x-')
    # plt.figure(figsize=[5, 4])
    # plt.plot(obj.PreWigth-obj._Var['integration_operator'], obj._Dim['prior_altitude'], 'x-', color='orange')

    # print(sum(obj.PreWigth * (0.97 * obj._Var['prior_co2'])))
    # print(sum(obj._Var['integration_operator'] * obj._Var['prior_co2'] * obj._Var['ak_xco2']))
    # print(sum(obj._Var['prior_co2_dry'] * obj._Var['prior_density']) / sum(
    #     obj._Var['prior_o2_dry'] * obj._Var['prior_density']) * 0.2095 * 1e6)
    #
    # print(obj._Var['xco2'])
