import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

import RC_math

ProColumns = ['No', 'Altitude[km]', 'Pressure[hPa]', 'Temperature[K]', 'O2_VMR[ppm]', 'H2O_VMR[ppm]',
              'CO2_VMR[ppm]', 'N2O_VMR[ppm]', 'CO_VMR[ppm]', 'CH4_VMR[ppm]']


class ProFile:
    # ProData_Path = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\USER_PROFILES\\'
    keyid = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    keyid_b2d = [0, 1, 2, 3, 9, 4, 5, 6, 7, 8]
    AltGrid = [0, 0.5, 1.5, 2.5, 4, 6, 8, 10, 13.5, 17, 22, 28, 64.5]  # 默认大气分层高度网格

    def __init__(self, init_fn, flag=None):
        self.init_fn = init_fn
        self.xco2 = None
        if flag == 'b2d':
            self.keyid = self.keyid_b2d
        self.m_PROFILE_Layer = None
        self.PreWeight = None
        self.AltGrid_Idx = None
        self.AltGrid_Alt = None
        self.AltGrid_Value = {}
        init_profile = pds.read_table(self.init_fn, sep='\s+', skiprows=1, header=None, encoding='utf-8')
        _df = pds.DataFrame()
        _df['No'] = init_profile[self.keyid[0]]
        _df['Altitude[km]'] = init_profile[self.keyid[1]].values
        _df['Pressure[hPa]'] = init_profile[self.keyid[2]].values
        _df['Temperature[K]'] = init_profile[self.keyid[3]].values
        _df['O2_VMR[ppm]'] = init_profile[self.keyid[4]].values
        _df['H2O_VMR[ppm]'] = init_profile[self.keyid[5]].values
        _df['CO2_VMR[ppm]'] = init_profile[self.keyid[6]].values
        _df['N2O_VMR[ppm]'] = init_profile[self.keyid[7]].values
        _df['CO_VMR[ppm]'] = init_profile[self.keyid[8]].values
        _df['CH4_VMR[ppm]'] = init_profile[self.keyid[9]].values
        self.m_PROFILE = _df
        self.PreWeight_Cal()
        self.xco2_cal()
        # self.Pro_Layer()

    def out_PROFILE(self, _outfn):
        self.m_PROFILE.to_csv(_outfn, sep='\t', header=True, index=False, na_rep='',
                              float_format='%.6f')

    # 根据地表压力&温度廓线构建压力廓线
    def PRO_Pressure(self, _SurPress):
        zkm = self.m_PROFILE['Altitude[km]'].values[::-1]
        tk = self.m_PROFILE['Temperature[K]'].values[::-1]
        _PRO_Pressure = np.zeros(len(zkm))
        _PRO_Pressure[0] = _SurPress
        for i in np.arange(1, len(zkm), 1):
            delta_zkm = (zkm[i] - zkm[i - 1]) * 1e3
            a = 18400 * (tk[i] / 273.15)
            b = delta_zkm / a
            _PRO_Pressure[i] = _PRO_Pressure[i - 1] / pow(10, b)
        self.m_PROFILE['Pressure[hPa]'] = _PRO_Pressure[::-1]

    # 大气廓线分层
    def Pro_Layer(self):
        pro_layer = self.m_PROFILE.copy(deep=True)
        self.AltGrid_Idx = []
        self.AltGrid_Alt = []
        for i in range(len(self.AltGrid) - 1):
            id = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], (self.AltGrid[i] + self.AltGrid[i + 1]) / 2)
            if i == 0:
                id = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], self.AltGrid[i])
            self.AltGrid_Idx.append(id)
            self.AltGrid_Alt.append((self.AltGrid[i] + self.AltGrid[i + 1]) / 2)
        # 大气各层廓线值定义为该层中间高度值
        self.AltGrid_Value['PreWeight'] = np.empty(len(self.AltGrid_Idx))
        for name in ['Temperature[K]', 'CO2_VMR[ppm]', 'H2O_VMR[ppm]']:
            self.AltGrid_Value[name] = np.empty(len(self.AltGrid_Idx))
            for i in range(len(self.AltGrid_Idx)):
                self.AltGrid_Value[name][i] = self.m_PROFILE[name].values[self.AltGrid_Idx[i]]
                id0 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], self.AltGrid[i])
                id1 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], self.AltGrid[i + 1])
                pro_layer[name].values[id1:id0 + 1] = self.AltGrid_Value[name][i]
                self.AltGrid_Value['PreWeight'][i] = self.PreWeight[self.AltGrid_Idx[i]]
        self.m_PROFILE_Layer = pro_layer
        return True

    def Layer_Value(self):
        if self.AltGrid_Value == {}:
            print(">>>>ERROR: Profile Layer_Value(self), self.AltGrid_Value == {}!")
            return False
        # 大气各层廓线值更新为 self.AltGrid_Value[name][i]
        for name in ['Temperature[K]', 'CO2_VMR[ppm]', 'H2O_VMR[ppm]']:
            for i in range(len(self.AltGrid_Idx)):
                id0 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], self.AltGrid[i])
                id1 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], self.AltGrid[i + 1])
                self.m_PROFILE_Layer[name].values[id1:id0 + 1] = self.AltGrid_Value[name][i]
        return True

    def userdef_co2(self, _zkm_grid=None, _co2_grid=None):
        if _zkm_grid is None and _co2_grid is None:
            zkm_grid = [0, 2, 7, 12, 30, 120]
            # co2_grid = [425, 422, 420, 410, 405, 405]
            co2_grid = [435, 425, 420, 420, 408, 408]   # 碳源
            # co2_grid = [405, 415, 420, 420, 408, 408]   # 碳汇
            # co2_grid = [420, 420, 420, 420, 420, 420]   # 碳中性
        else:
            zkm_grid = _zkm_grid
            co2_grid = _co2_grid
        co2_pro = []
        for i in range(len(zkm_grid) - 1):
            id0 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], zkm_grid[i])
            id1 = RC_math.find_closest(self.m_PROFILE['Altitude[km]'], zkm_grid[i + 1])
            z0 = zkm_grid[i]
            z1 = zkm_grid[i + 1]
            v0 = co2_grid[i]
            v1 = co2_grid[i + 1]
            co2_seg = [(v1 - v0) / (z1 - z0) * (self.m_PROFILE['Altitude[km]'][ii] - z0) + v0 for ii in
                       np.arange(id1 + 1, id0 + 1, 1)]
            co2_pro.extend(co2_seg[::-1])
        co2_pro.extend([co2_pro[-1]])
        self.m_PROFILE['CO2_VMR[ppm]'] = np.asarray(co2_pro)[::-1]
        self.xco2_cal()

    # 压力权重函数计算 (OCO-2方法)
    def PreWeight_Cal(self):
        h_temp = np.ones(len(self.m_PROFILE['Pressure[hPa]']))
        P_sur = self.m_PROFILE['Pressure[hPa]'].values[-1]
        P_pro = self.m_PROFILE['Pressure[hPa]'].values[::-1]
        # zkm_new, P_new = RC_math.Lagrange_inter(self.m_PROFILE['Altitude[km]'], self.m_PROFILE['Pressure[hPa]'], 0.5)
        # h_temp = np.ones(len(zkm_new))
        # h_new = np.ones(len(self.m_PROFILE['Pressure[hPa]']))
        # P_sur = P_new[0]
        # P_pro = P_new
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
        self.PreWeight = h_temp[::-1]
        # for i in range(len(h_new)):
        #     idx = RC_math.find_closest(zkm_new, self.m_PROFILE['Altitude[km]'][i])
        #     h_new[i] = h_temp[idx]
        # self.PreWeight = h_new
        # plt.figure()
        # plt.plot(self.PreWeight, self.m_PROFILE['Altitude[km]'],'.-')
        # plt.title("PreWeight")
        # plt.show()

    def xco2_cal(self):
        self.xco2 = 0
        for i in range(len(self.PreWeight)):
            self.xco2 = self.xco2 + self.PreWeight[i] * self.m_PROFILE['CO2_VMR[ppm]'][i]
        return self.xco2

    def plt_pro(self):
        fig = plt.figure(figsize=(14, 8))
        fig.suptitle('Profile:{}\nxco2={}'.format(self.init_fn,self.xco2), fontsize=13)
        ax1 = plt.subplot2grid((7, 11), (0, 0), rowspan=3, colspan=3)
        ax1.plot(self.m_PROFILE['Pressure[hPa]'], self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('Pressure[hPa]')
        ax1 = plt.subplot2grid((7, 11), (4, 0), rowspan=3, colspan=3)
        ax1.plot(self.PreWeight, self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('PreWeight')
        ax1 = plt.subplot2grid((7, 11), (0, 4), rowspan=3, colspan=3)
        ax1.plot(self.m_PROFILE['Temperature[K]'], self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('Temperature[K]')
        ax1 = plt.subplot2grid((7, 11), (4, 4), rowspan=3, colspan=3)
        ax1.plot(self.m_PROFILE['O2_VMR[ppm]'], self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('O2_VMR[ppm]')
        ax1 = plt.subplot2grid((7, 11), (0, 8), rowspan=3, colspan=3)
        ax1.plot(self.m_PROFILE['H2O_VMR[ppm]'], self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('H2O_VMR[ppm]')
        ax1 = plt.subplot2grid((7, 11), (4, 8), rowspan=3, colspan=3)
        ax1.plot(self.m_PROFILE['CO2_VMR[ppm]'], self.m_PROFILE['Altitude[km]'], '.-')
        ax1.set_title('CO2_VMR[ppm]')
        plt.show()


# TCCON大气廓线等间隔(0.5km)插值后与 usstandar高层大气廓线拼接
def Profile_Split(_lowProfn, _heighProfn, _outfn):
    _obj0 = ProFile(_heighProfn)
    _obj1 = ProFile(_lowProfn)
    if _obj0.m_PROFILE['Altitude[km]'].values[0] > _obj1.m_PROFILE['Altitude[km]'].values[0]:
        obj0 = _obj0  # 高层大气廓线
        obj1 = _obj1  # TCCON中低层大气廓线
    else:
        obj0 = _obj1
        obj1 = _obj0
    idx = (np.abs(obj0.m_PROFILE['Altitude[km]'].values - obj1.m_PROFILE['Altitude[km]'].values[0])).argmin()  # 拼接点
    # TCCON中底层大气廓线等间隔插值(0.5km)
    dfnew_i = pds.DataFrame()
    for name in obj1.m_PROFILE.keys():
        if name == 'No' or name == 'Altitude[km]':
            continue
        zkm_new, value_new = RC_math.Lagrange_inter(obj1.m_PROFILE['Altitude[km]'], obj1.m_PROFILE[name], 0.5)
        dfnew_i['Altitude[km]'] = zkm_new[::-1]
        dfnew_i[name] = value_new[::-1]
    # 大气廓线拼接
    dfnew_s = pds.DataFrame()
    for name in dfnew_i.keys():
        value_s = np.append(obj0.m_PROFILE[name][0:idx], dfnew_i[name])
        dfnew_s[name] = value_s

    dfnew_s['No'] = np.arange(0, len(dfnew_s['Altitude[km]']), 1)[::-1]
    dfnew_s.insert(0, 'No', dfnew_s.pop('No'))
    # 输出到文件
    dfnew_s.to_csv(_outfn, sep='\t', header=True, index=False, na_rep='',
                   float_format='%.6f')
    print("Profile_Split()>> Outfile:%s" % _outfn)
    return dfnew_s


if __name__ == '__main__':
    fp0 = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\USER_PROFILES\RC\usstandard\\'
    obj = ProFile(fp0+'usstandard.dat')
    obj.m_PROFILE['O2_VMR[ppm]'] = obj.m_PROFILE['O2_VMR[ppm]']*0.01
    obj.out_PROFILE(fp0+'usstandard_O2_scal0.01.dat')

    zkm_grid = [0, 2, 7, 12, 30, 120]
    co2_grid = [435, 425, 420, 420, 408, 408]
    obj.userdef_co2(zkm_grid,co2_grid)
    obj.xco2_cal()
    print(obj.xco2)
    obj.plt_pro()

    zkm_grid = [0, 2, 7, 12, 30, 120]
    co2_grid = [445, 435, 420, 420, 408, 408]
    obj.userdef_co2(zkm_grid,co2_grid)
    obj.xco2_cal()
    print(obj.xco2)
    obj.plt_pro()

    zkm_grid = [0, 2, 7, 12, 30, 120]
    co2_grid = np.asarray([435, 425, 420, 420, 408,408])*(1+np.asarray([0.02278247, 0.02501191, -0.00384187, 0.00200275, -0.00159663,0]))
    obj.userdef_co2(zkm_grid,co2_grid)
    obj.xco2_cal()
    print(obj.xco2)
    obj.plt_pro()

    """
    fp = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\\USER_PROFILES\RC\SubarcSum\\'
    key = 'subarcsum'
    df_h2o = pds.read_table(fp+key+'_h2o_.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['Pressure[hPa]'] = df_h2o[2].values
    obj.m_PROFILE['Temperature[K]'] = df_h2o[3].values
    obj.m_PROFILE['H2O_VMR[ppm]'] = df_h2o[4].values

    df_h2o = pds.read_table(fp+key+'_o2__.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['O2_VMR[ppm]'] = df_h2o[4].values
    df_h2o = pds.read_table(fp+key+'_co2_.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['CO2_VMR[ppm]'] = df_h2o[4].values
    df_h2o = pds.read_table(fp+key+'_n2o_.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['N2O_VMR[ppm]'] = df_h2o[4].values
    df_h2o = pds.read_table(fp+key+'_co__.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['CO_VMR[ppm]'] = df_h2o[4].values
    df_h2o = pds.read_table(fp+key+'_ch4_.dat', sep='\s+', skiprows=3, header=None, encoding='utf-8')
    obj.m_PROFILE['CH4_VMR[ppm]'] = df_h2o[4].values
    obj.plt_pro()
    obj.PreWeight_Cal()
    obj.plt_pro()
    # obj.out_PROFILE(fp+key+'.dat')
    """

    """
    b2d_fp = r"D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\PROFILES\B2D\IR\\"
    us_fn = fp + 'usstandard.dat'
    TCCON_timeID = 59494


    # Profile_Split(hf_fn, us_fn,proSp_fn)

    # obj = ProFile(
    #     "D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\PROFILES\B2D\IR\mon02lat65n.b2d",
    #     'b2d')
    # obj1 = ProFile(b2d_fp+'mon11lat65n.b2d','b2d')
    obj = ProFile(us_fn)
    xco2 = obj.xco2_cal()
    print(xco2)
    obj.userdef_co2()
    xco2 = obj.xco2_cal()
    print(xco2)
    obj.out_PROFILE(fp + '\\US\\usstandard_xco{:.2f}.dat'.format(xco2))
    co2_vmr = obj.m_PROFILE['CO2_VMR[ppm]']
    for i in np.arange(1, 11, 1):
        obj.m_PROFILE['CO2_VMR[ppm]'] = co2_vmr * (1 - i * 0.002)
        xco2 = obj.xco2_cal()
        print(xco2)
        obj.out_PROFILE(fp + '\\US\\usstandard_xco{:.2f}.dat'.format(xco2))

    # plt.figure()
    # plt.plot(obj.m_PROFILE['Pressure[hPa]'],obj.m_PROFILE['Altitude[km]'])
    # plt.plot(obj.m_PROFILE_Layer['Pressure[hPa]'],obj.m_PROFILE['Altitude[km]'])
    #
    # print(obj.AltGrid_Value['PreWeight'])
    # plt.figure()
    # plt.plot(obj.m_PROFILE_Layer['Pressure[hPa]'],obj.m_PROFILE['Altitude[km]'])
    # plt.figure()
    # obj.PreWeight_Cal()
    # plt.plot(obj.PreWeight,obj.m_PROFILE['Altitude[km]'],'x-')
    # plt.plot(obj.AltGrid_Value['PreWeight'], obj.AltGrid[:-1],'rx')
    # plt.show()
    # for _key in ProColumns[2:]:
    #     plt.figure()
    #     plt.plot(obj1.m_PROFILE[_key], obj1.m_PROFILE['Altitude[km]'])
    #     plt.plot(obj.m_PROFILE[_key], obj.m_PROFILE['Altitude[km]'])
    #     plt.title(_key)

    # plt.plot(obj.m_PROFILE_Layer['CO2_VMR[ppm]'], obj.m_PROFILE_Layer['Altitude[km]'])
    # plt.plot(obj.AltGrid_Value['CO2_VMR[ppm]'], obj.AltGrid_Alt, 'rx')
    #
    # obj.AltGrid_Value['CO2_VMR[ppm]'] = obj.AltGrid_Value['CO2_VMR[ppm]']*0.993
    # obj.Layer_Value()
    # # obj.out_PROFILE(proLa_fn)
    # plt.plot(obj.m_PROFILE_Layer['CO2_VMR[ppm]'], obj.m_PROFILE_Layer['Altitude[km]'], '.-')
    # plt.plot(obj.AltGrid_Value['CO2_VMR[ppm]'], obj.AltGrid_Alt, 'rx')

    # plt.show()
        """
    """
    filepath = r"D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\PROFILES\B2D\IR\\"
    plt.figure(figsize=[8, 6])
    for j in [5 + i * 10 for i in np.arange(1, 5, 1)]:
        for i in range(10, 13):
            filename = filepath + 'mon{}lat{}n.b2d'.format(i, j)
            df_profile = pds.read_table(filename, sep='\s+', skiprows=3, header=None, encoding='utf-8')
            _df = pds.DataFrame()
            _df['Altitude[km]'] = df_profile[1]
            _df['Pressure[hPa]'] = df_profile[2]
            _df['Temperature[K]'] = df_profile[3]
            plt.plot(_df['Pressure[hPa]'], _df['Altitude[km]'], '-', linewidth=0.8, markersize=3,
                     label='mon0{}lat{}n'.format(i, j))
            # plt.plot(_df['Temperature[K]'], _df['Altitude[km]'], '.', linewidth=0.8, markersize=3, label='mon0{}lat{}n'.format(i, j))

            plt.xlabel('Pressure[hPa]')
            plt.ylabel('Temperature[K]')
            # plt.plot(_df['Temperature[K]'], _df['Pressure[hPa]'], '.-', linewidth=0.8, markersize=1, label='mon0{}lat{}n'.format(i, j))
            # plt.xlabel('Temperature[K]')
            # plt.ylabel('Pressure[hPa]')
        # plt.legend()
    # for v in _df['Altitude[km]'].values:
    #     plt.axvline(v, linewidth=0.8, )
    plt.show()
    """
