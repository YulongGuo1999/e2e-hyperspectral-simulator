import numpy as np
import pandas as pds
from scipy import interpolate
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.pyplot import figure
import SCIATRAN as scia
import math
import m_ils
import m_math
import m_solar



# @获取高分辨率太阳光谱、夫郎禾费吸收线位置
def get_solar_data(band):
    # 三个波段太阳夫郎禾费吸收线位置
    Frhf_o2 = [758.812, 761.909, 764.238, 765.972, 767.178, 768.239, 770.110, 772.975, 774.486, 777.41]
    Frhf_wco2 = [1596.44576, 1598.5128, 1600.21198, 1606.44183, 1612.03891, 1613.03379, 1619.02472]
    Frhf_sco2 = [2044.99884, 2054.42965, 2056.96095, 2058.98328, 2060.84445, 2063.53385, 2070.42751, 2074.2549]
    if band == 1:
        solar_irrad_filename = r'solar_irrad/irrad755nm-779nm.csv'  # O2波段高分辨率太阳光谱数据
        m_Frhf = Frhf_o2
    elif band == 3:
        solar_irrad_filename = r'./solar_irrad/irradabs1920-2100nm.csv'
        m_Frhf = Frhf_sco2
    elif band == 2:
        solar_irrad_filename = r'./solar_irrad/irradabs1560-1740nm.csv'
        m_Frhf = Frhf_wco2
    [m_solar_wl, m_solar_irrad] = m_solar.open_solar_irrad(solar_irrad_filename)
    solar_data_dict = {"solar_wl": m_solar_wl, "solar_irrad": m_solar_irrad, "Frhf": m_Frhf}
    return solar_data_dict


if __name__ == '__main__':
    band = 3
    measure_data_dict = get_measure_data(band)
    wl_line = measure_data_dict["wl_line"]
    sample_data_line = measure_data_dict["sample_data_line"]
    delta_lambda_line = measure_data_dict["delta_lambda_line"]
    relative_response_line = measure_data_dict["relative_response_line"]
    sample_sub_line = measure_data_dict["sample_sub_line"]
    solar_data_dict = get_solar_data(band)
    solar_wl = solar_data_dict["solar_wl"]
    solar_irrad = solar_data_dict["solar_irrad"]
    Frhf = solar_data_dict["Frhf"]
    # irrad_conv = m_solar.ils_convolution(delta_lambda_line, relative_response_line, wl_line, solar_wl, solar_irrad)  # 与 ILS卷积
    plt.figure()
    # plt.subplot(3,1,1)
    # plt.plot(solar_irrad[20474:35971],color="y", linewidth=0.8)
    # plt.subplot(3,1,2)
    # plt.plot(sample_data_line,color = 'b', linewidth=0.8)
    # plt.subplot(3,1,3)

    # plt.plot(wl_line,irrad_conv,'b.-')
    plt.subplot(211)
    plt.plot(sample_data_line, color='b', linewidth=0.8)
    plt.subplot(212)
    plt.plot(sample_sub_line,color = 'r',linewidth=0.8)
    plt.show()

    for frhf in Frhf:
        # 从校正后光谱维中心波长表中查找与夫郎禾费吸收线波长位置最近的光谱维像元下标
        frhf_idex = m_math.find_closest(wl_line, frhf)
        if frhf_idex != -1:
            ils = interpolate.interp1d(delta_lambda_line[frhf_idex], relative_response_line[frhf_idex], kind='cubic')
            idex_min = np.argwhere(abs(solar_wl - (wl_line[frhf_idex] + delta_lambda_line[frhf_idex][0])) < 0.002)[0][0]
            idex_max = np.argwhere(abs(solar_wl - (wl_line[frhf_idex] + delta_lambda_line[frhf_idex][-1])) < 0.002)[0][0]
            x0 = np.arange(wl_line[frhf_idex]-0.199,wl_line[frhf_idex]+0.2,0.001)
            x2 = np.arange(wl_line[frhf_idex] - 0.195, wl_line[frhf_idex] + 0.204, 0.001)
            x = np.arange(-0.7,0.7,0.001)
            m_math.fir_gaussian_fit(x,ils(x),[1,0,0.065])
            solar_temp = solar_irrad[idex_min:idex_max]
            plt.figure()
            plt.plot(x0, solar_temp)
            j = -2
            for i in range(5):
                res = 0.04
                x_i = np.arange(wl_line[frhf_idex] - 0.199+j*res, wl_line[frhf_idex] + 0.2+j*res, 0.001)
                j=j+1
                plt.plot(x_i,ils(np.arange(-0.2,0.2,0.001)),linewidth=0.8)
            plt.show()
        if frhf_idex != -1:
            pane_len = 5
            sample_temp = irrad_conv[frhf_idex - 3:frhf_idex + 4]  # 选取光谱维像元左右 ±2的窗口
            # print(sample_temp), plt.figure(), plt.plot(sample_temp), plt.show()
            peak_idx = m_math.find_peak(sample_temp)  # 窗口中查找极值点
            if peak_idx != -1:
                # 提取以极值点为中心的宽度为5的数据窗口
                sample_temp = irrad_conv[frhf_idex + peak_idx - 5:frhf_idex + peak_idx]
                sample_temp_wl = wl_line[frhf_idex + peak_idx - 5:frhf_idex + peak_idx]
                fig, ax = plt.subplots()
                ax.plot(sample_temp_wl, sample_temp, "x", markersize=8, color='b'),
                # x_arr = [i for i in range(5)]
                # 拉格朗日插值
                x = np.arange(sample_temp_wl[0], sample_temp_wl[4], 0.001)
                y_lagr = [0 for j in range(len(x))]
                for i in range(len(x)):
                    y_lagr[i] = m_math.Lagrange(sample_temp_wl, sample_temp, x[i])
                p0=[]
                for i in range(3):
                    p0.append(-sample_temp[i+1])
                    p0.append(sample_temp_wl[i+1])
                    p0.append(0.16)
                m_math.gaussian_fit1(x,y_lagr,p0)
                ax.plot(x, y_lagr, color="y", linewidth=1)
                lagr_peak = m_math.find_peak(y_lagr)
                ax.plot(x[lagr_peak], y_lagr[lagr_peak], "o", markersize=8, color='r')
                ax.text(x[lagr_peak], y_lagr[lagr_peak] + 0.01, x[lagr_peak], fontsize=12, color="black",
                        style="italic",
                        verticalalignment='center')
                ax.axvline(frhf, color='r')
                ax.text(frhf - 0.01, y_lagr[lagr_peak] + 0.05, frhf, fontsize=12, color="black", style="italic",
                        verticalalignment='center')
                print(x[lagr_peak] - frhf)
                # 三次样条函数插值
                f = interpolate.interp1d(sample_temp_wl, sample_temp, kind='cubic')
                y_inter = f(x)
                ax.plot(x, y_inter, color="b", linewidth=1)
                plt.show()

