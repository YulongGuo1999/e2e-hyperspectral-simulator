import random
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import pandas as pds
from scipy import interpolate
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.pyplot import figure
import os
import SCIATRAN as scia
from matplotlib.pyplot import MultipleLocator
from matplotlib.patches import Rectangle, Ellipse, FancyBboxPatch, ConnectionPatch
import math
import m_ils
import m_math
import m_solar
import glob
import sc_define as Def
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib import rcParams

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# plt.rcParams.update({
#     "font.family": "serif",  # 衬线字体（学术期刊常用）
#     "font.size": 12,  # 正文字号
#     "axes.labelsize": 14,  # 坐标轴标签字号
#     "axes.titlesize": 14,  # 标题字号
#     "axes.linewidth": 1.2,  # 坐标轴线宽
#     "xtick.direction": "in",  # 刻度线朝内
#     "ytick.direction": "in",
#     "xtick.major.size": 5,  # 主刻度长度
#     "ytick.major.size": 5,
#     "xtick.minor.visible": True,  # 显示次刻度
#     "ytick.minor.visible": True,
#     "grid.color": "0.85",  # 浅灰色网格
#     "grid.linestyle": "--",
#     "grid.linewidth": 0.8,
# })

plt.rcParams.update({
    'font.family': 'SimHei',  # 使用黑体支持中文
    'axes.unicode_minus': False,  # 解决负号显示问题
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,  # 稍微减小图例字体
    'legend.frameon': True,
    'legend.framealpha': 0.8,
    'legend.edgecolor': 'black',
    'lines.linewidth': 1.2,  # 增加线宽
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.3,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'

SaveRootPath = r'D:\博士毕业论文\插图\第四章\\'
IsSaveFlag = True


# 获取某波段太阳夫郎禾费吸收线位置 (filepath: r'./solar/Kurucz/{bname}_frhf_position.csv')
def get_frhf(filepath, flag=2):
    Frhf_position = pds.read_table(filepath, usecols=[0],
                                   sep=',', header=None, encoding='utf-8', dtype=float).values.reshape(-1)
    Frhf_flag = pds.read_table(filepath, usecols=[1],
                               sep=',', header=None, encoding='utf-8', dtype=int).values.reshape(-1)
    Frhf_position0 = []
    Frhf_position1 = []
    Frhf_position_1 = []
    Frhf_position_2 = []
    for (p, f) in zip(Frhf_position, Frhf_flag):
        if f == 0:
            Frhf_position0.append(p)
        elif f == 1:
            Frhf_position1.append(p)
        elif f == -1:
            Frhf_position_1.append(p)
        elif f == -2:
            Frhf_position_2.append(p)
    if flag == 0:
        return Frhf_position0  # 受吸收峰不对称性影响，需进行系统误差订正
    elif flag == 1:
        return Frhf_position1  # 可直接用于波长定标
    elif flag == -1:
        return Frhf_position_1  # 受吸收峰不对称程度影响较大
    elif flag == -2:
        return Frhf_position_2  # 峰值过小或宽度较窄
    elif flag == 2:
        return Frhf_position0 + Frhf_position1  # 可直接/间接用于波长定标
    elif flag == -3:
        return Frhf_position_1 + Frhf_position_2  # 不可用于波长定标
    else:
        return Frhf_position0 + Frhf_position1 + Frhf_position_1 + Frhf_position_2  # 阈值法选取谱段全部吸收线


# 获取波段典型太阳夫郎禾费吸收线位置
def get_typical_frhf(band):
    ABO2_Typical_Frh = [753.323, 755.769, 757.614, 758.812, 761.909, 764.238, 767.178]

    # 1602.611(SysType: 1; RmType:2), 1612.039(SysType: 0; RmType:1)
    WCO2_Typical_Frhf = [1596.446, 1598.513, 1602.611, 1606.442, 1612.039, 1617.943, 1623.009]

    # 2050.339(SysType: 0; RmType:1),  2063.533(SysType: 1; RmType:2), 2070.436(SysType: 0; RmType:1),
    # 2076.84(SysType: 1; RmType:1)
    SCO2_Typical_Frhf = [2045.0, 2050.339, 2058.983, 2060.845, 2063.533, 2070.436, 2076.84]

    # 2297.118(SysType: 1; RmType:2),  2315.095(SysType: 0; RmType:1),  2301.313(SysType: 1; RmType:2),
    # 2076.84(SysType: 1; RmType:1)
    CH4_Typical_Frhf = [2281.421, 2286.393, 2297.118, 2301.313, 2307.842, 2315.095, 2318.798]

    Typical_Frhf = [ABO2_Typical_Frh, WCO2_Typical_Frhf, SCO2_Typical_Frhf, CH4_Typical_Frhf]

    if band in [0, 1, 2, 3]:
        return Typical_Frhf[band]
    else:
        return Typical_Frhf


# 获取高分辨率太阳光谱、夫郎禾费吸收线位置
def get_solar_data(band):
    if band == 0:
        solar_irrad_filename = r'./solar/Kurucz/750-780nm_001res.csv'  # O2波段高分辨率太阳光谱数据
        frhf_position_filename = r'./solar/Kurucz/ABO2_frhf_position.csv'  # O2波段夫郎禾费吸收线位置
    elif band == 1:
        solar_irrad_filename = r'./solar/Kurucz/1590-1630nm_001res.csv'
        frhf_position_filename = r'./solar/Kurucz/WCO2_frhf_position.csv'  # WCO2波段夫郎禾费吸收线位置
    elif band == 2:
        solar_irrad_filename = r'./solar/Kurucz/2035-2085nm_001res.csv'
        frhf_position_filename = r'./solar/Kurucz/SCO2_frhf_position.csv'  # SCO2波段夫郎禾费吸收线位置
    elif band == 3:
        solar_irrad_filename = r'./solar/Kurucz/2270-2330nm_001res.csv'
        frhf_position_filename = r'./solar/Kurucz/CH4_frhf_position.csv'  # CH4波段夫郎禾费吸收线位置

    [m_solar_wl, m_solar_irrad] = m_solar.open_solar_irrad(solar_irrad_filename)
    m_Frhf = get_frhf(frhf_position_filename, 2)  # 获取全部可用吸收线
    solar_data_dict = {"solar_wl": m_solar_wl, "solar_irrad": m_solar_irrad, "Frhf": m_Frhf}
    return solar_data_dict


# @定义采样中心波长(起始波长，光谱分辨率，光谱采样率，谱段宽度)
def simu_sample_wl(wl_beg, res, N_sr, wl_len):
    delta_l = res / N_sr  # 光谱采样间隔
    width = int(wl_len / delta_l)  # 光谱维像元数宽度
    # res/N_sr 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex = np.arange(0, width, 1)
    wl_measure = np.empty(width)
    for j in range(width):
        wl_measure[j] = wl_beg + delta_l * j
    # res/N_sr/10 采样间隔光谱维像元序号与对应中心波长值列表
    wl_idex_01res = np.arange(0, width, 0.1)
    wl_measure_01res = np.empty(width * 10)
    for j in range(width * 10):
        wl_measure_01res[j] = wl_beg + delta_l * (j / 10)
    return [wl_idex, wl_measure, wl_idex_01res, wl_measure_01res]


# 阈值法进行郎禾费吸收峰初筛
def find_frhf_threshold(m_band_i):
    data_dict = get_solar_data(m_band_i)
    solar_wl = data_dict["solar_wl"]
    solar_irrad = data_dict["solar_irrad"]
    # 谱段波长范围
    wl_start = Def.Wl_Beg_List[m_band_i]
    wl_end = wl_start + Def.Seg_W_List[m_band_i]
    # 阈值法进行吸收线初筛
    m_solar.find_solar_frhf(solar_wl, solar_irrad, wl_start, wl_end, m_band_i)


# 谱段夫郎禾费吸收峰位置示意图 (高分辨率, 可用/不可用吸收线)
def all_frhf_position():
    # 创建图形，优化子图布局
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=False)
    fig.subplots_adjust(hspace=0.15, wspace=0.1,
                        left=0.12, right=0.95,
                        top=0.95, bottom=0.08)

    # 定义颜色和标记
    COLORS = {
        'solar_spectrum': '#2E4053',  # 深蓝灰色，更符合学术图表
        'available_line': '#E74C3C',  # 红色，用于可用吸收线
        'unavailable_line': '#7F8C8D',  # 灰色，用于不可用吸收线
        'grid': '#D5D8DC',  # 浅灰色网格
    }

    MARKERS = {
        'available': 'o',  # 圆形
        'unavailable': 'x',  # 叉号
    }

    # 加载数据
    # 不可用于波长定标的吸收线
    Frhf_ABO2_3 = get_frhf('./solar/Kurucz/ABO2_frhf_position.csv', -3)
    Frhf_WCO2_3 = get_frhf('./solar/Kurucz/WCO2_frhf_position.csv', -3)
    Frhf_SCO2_3 = get_frhf('./solar/Kurucz/SCO2_frhf_position.csv', -3)
    Frhf_CH4_3 = get_frhf('./solar/Kurucz/CH4_frhf_position.csv', -3)

    # 可用于波长定标的吸收线
    Frhf_ABO22 = get_frhf('./solar/Kurucz/ABO2_frhf_position.csv', 2)
    Frhf_WCO22 = get_frhf('./solar/Kurucz/WCO2_frhf_position.csv', 2)
    Frhf_SCO22 = get_frhf('./solar/Kurucz/SCO2_frhf_position.csv', 2)
    Frhf_CH42 = get_frhf('./solar/Kurucz/CH4_frhf_position.csv', 2)

    Frhf_all2 = [Frhf_ABO22, Frhf_WCO22, Frhf_SCO22, Frhf_CH42]
    Frhf_all_3 = [Frhf_ABO2_3, Frhf_WCO2_3, Frhf_SCO2_3, Frhf_CH4_3]

    # 绘制每个谱段
    for band_idx in range(4):
        ax = axes[band_idx]

        # 获取太阳光谱数据
        data_dict = get_solar_data(band_idx)
        solar_wl = data_dict["solar_wl"]
        solar_irrad = data_dict["solar_irrad"]

        # 当前谱段的吸收线
        Frhf_available = Frhf_all2[band_idx]
        Frhf_unavailable = Frhf_all_3[band_idx]

        # 谱段波长范围
        wl_beg = Def.Wl_Beg_List[band_idx]
        wl_end = wl_beg + Def.Seg_W_List[band_idx]

        # 提取当前谱段数据
        irrad_photons = scia.irrad_photon(solar_wl, solar_irrad)
        idx_beg = m_math.find_closest(solar_wl, wl_beg)
        idx_end = m_math.find_closest(solar_wl, wl_end)

        # 扩展边界用于显示
        solar_wl_section = solar_wl[idx_beg - 20: idx_end + 20]
        solar_rad_section = irrad_photons[idx_beg - 20: idx_end + 20]
        solar_rad_section = np.array(solar_rad_section) / 1e21  # 归一化

        # 绘制太阳光谱
        ax.plot(solar_wl_section, solar_rad_section,
                color=COLORS['solar_spectrum'],
                linewidth=0.8,
                alpha=0.9,
                label='Solar spectrum')

        # 标记可用吸收线
        for frhf_wl in Frhf_available:
            idx = m_math.find_closest(solar_wl_section, frhf_wl)
            if idx != -1:
                # # 在吸收线位置绘制垂直线
                # ax.axvline(x=solar_wl_section[idx],
                #            ymin=0.05, ymax=0.95,
                #            color=COLORS['available_line'],
                #            linewidth=0.5,
                #            alpha=0.6,
                #            linestyle='--')
                # 标记吸收线位置
                ax.scatter(solar_wl_section[idx], solar_rad_section[idx],
                           color=COLORS['available_line'],
                           marker=MARKERS['available'],
                           s=20,  # 点的大小
                           edgecolors='white',
                           linewidths=0.5,
                           zorder=5,
                           label='Available lines' if idx == 0 else "")

        # 标记不可用吸收线
        for frhf_wl in Frhf_unavailable:
            idx = m_math.find_closest(solar_wl_section, frhf_wl)
            # if idx != -1:
            #     # 标记吸收线位置
            #     ax.scatter(solar_wl_section[idx], solar_rad_section[idx],
            #                color=COLORS['unavailable_line'],
            #                marker=MARKERS['unavailable'],
            #                s=20,
            #                edgecolors='white',
            #                linewidths=1,
            #                zorder=5,
            #                label='Unavailable lines' if idx == 0 else "")

        # 设置谱段标题
        ax.text(0.02, 0.1, Def.Fig_BandName[band_idx],
                transform=ax.transAxes,
                fontsize=10,
                fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # 设置网格
        ax.grid(True, which='major', linestyle='-', linewidth=0.3, alpha=0.5)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.2, alpha=0.3)

        # 设置刻度
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴范围，留出空间给图例
        y_min, y_max = np.min(solar_rad_section), np.max(solar_rad_section)
        ax.set_ylim(y_min * 0.8, y_max * 1.1)

    # 设置X轴标签（仅最下方子图）
    axes[-1].set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')

    # 设置Y轴标签
    fig.text(0.04, 0.5,
             'Irradiance (10$^{21}$ photons·s$^{-1}$·m$^{-2}$·μm$^{-1}$)',
             va='center',
             rotation='vertical',
             fontsize=12,
             fontweight='bold')

    # 添加图例
    # 创建自定义图例
    legend_elements = [
        Line2D([0], [0], color=COLORS['solar_spectrum'], lw=1, label='Solar Spectrum'),
        Line2D([0], [0], marker=MARKERS['available'], color='w',
               markerfacecolor=COLORS['available_line'], markersize=8,
               label='Fraunhofer Lines', markeredgecolor=COLORS['available_line']),
        # Line2D([0], [0], marker=MARKERS['unavailable'], color='w',
        #        markerfacecolor=COLORS['unavailable_line'], markersize=8,
        #        label='无效吸收线', markeredgecolor=COLORS['unavailable_line']),
        # Line2D([0], [0], color=COLORS['available_line'], lw=0.5,
        #        linestyle='--', label='Absorption line position')
    ]

    fig.legend(handles=legend_elements,
               loc='lower right',
               ncol=2,
               bbox_to_anchor=(0.95, 0.01),
               frameon=True,
               fancybox=True,
               fontsize=9)

    # # 添加总标题
    # plt.suptitle('Solar Fraunhofer Lines for On-Orbit Wavelength Calibration',
    #              fontsize=12,
    #              fontweight='bold',
    #              y=0.98)

    # 添加子图编号
    for i, ax in enumerate(axes):
        ax.text(0.98, 0.95, f'({chr(97 + i)})',  # (a), (b), (c), (d)
                transform=ax.transAxes,
                fontsize=11,
                fontweight='bold',
                verticalalignment='top',
                horizontalalignment='right')

    plt.show()

    if IsSaveFlag:
        fig.savefig(SaveRootPath + '四谱段吸收线_全部可用.png', dpi=300, bbox_inches='tight')

    return fig, axes


# 主绘图函数：四谱段夫朗禾费吸收峰位置示意图（系统误差分类）
def all_frhf_system_error(sys_frhf_data=None):
    """
    绘制四个谱段的夫朗禾费吸收线系统误差分类示意图

    参数:
        sys_frhf_data: 系统误差分类吸收线数据
    """

    # 创建图形和子图
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=False)
    plt.subplots_adjust(hspace=0.25, left=0.1, right=0.95, top=0.95, bottom=0.08)

    # 学术严谨配色方案 - 使用科学出版常用的配色
    COLOR_SCHEME = {
        'solar_spectrum': '#2E4053',  # 深蓝 - 太阳光谱（Nature/Science常用深蓝色）#2E4053  '#003f5c'
        'type0_line': '#2f4b7c',  # 蓝紫色 - 高质量吸收线
        'type1_line': '#665191',  # 紫色 - 低质量吸收线
        'type2_line': '#a05195',  # 紫红色 - 中等质量吸收线
        'grid': '#D5D8DC',  # 浅灰色网格
        'background': '#f5f7fa'  # 极浅蓝灰背景
    }

    # 学术严谨标记方案
    MARKER_SCHEME = {
        'type0': 'D',  # 菱形 - 高质量（最稳定）
        'type1': '^',  # 上三角形 - 低质量
        'type2': 's',  # 正方形 - 中等质量
    }

    MARKER_SIZE = 30  # 标记大小

    # 绘制每个谱段
    for band_idx in range(4):
        ax = axes[band_idx]
        # 获取太阳光谱数据
        spectrum_data = get_solar_data(band_idx)
        m_wavelengths = spectrum_data['solar_wl']
        m_irradiance = spectrum_data['solar_irrad']

        # 谱段波长范围
        wl_start = Def.Wl_Beg_List[band_idx]
        wl_end = wl_start + Def.Seg_W_List[band_idx]

        # 提取当前谱段数据
        irrad_photons = scia.irrad_photon(m_wavelengths, m_irradiance)
        idx_beg = m_math.find_closest(m_wavelengths, wl_start)
        idx_end = m_math.find_closest(m_wavelengths, wl_end)

        # 扩展边界用于显示
        wavelengths = m_wavelengths[idx_beg - 20: idx_end + 20]
        photon_irradiance = irrad_photons[idx_beg - 20: idx_end + 20]
        photon_irradiance = np.array(photon_irradiance) / 1e21  # 归一化

        # 获取当前谱段的系统误差分类吸收线
        frhf_type0 = sys_frhf_data[band_idx][0]  # 系统误差 < FWHM/20
        frhf_type1 = sys_frhf_data[band_idx][1]  # FWHM/10 > 系统误差 > FWHM/20
        frhf_type2 = sys_frhf_data[band_idx][2]  # 系统误差 > FWHM/10

        # 设置子图背景色
        # ax.set_facecolor(COLOR_SCHEME['background'])

        # 绘制太阳光谱曲线
        ax.plot(wavelengths, photon_irradiance,
                color=COLOR_SCHEME['solar_spectrum'],
                linewidth=0.8,
                alpha=0.9,
                label='Solar spectrum',
                zorder=1)

        # 标记类型2吸收线（高质量）
        type2_handled = False
        for frhf_wl in frhf_type2:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'SE < FWHM/20' if not type2_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type2_line'],
                               marker=MARKER_SCHEME['type2'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type2_handled = True

        # 标记类型0吸收线（低质量）
        type0_handled = False
        for frhf_wl in frhf_type0:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'SE > FWHM/10' if not type0_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type0_line'],
                               marker=MARKER_SCHEME['type0'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type0_handled = True

        # 标记类型1吸收线（中等质量）
        type1_handled = False
        for frhf_wl in frhf_type1:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'FWHM/10 > SE > FWHM/20' if not type1_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type1_line'],
                               marker=MARKER_SCHEME['type1'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type1_handled = True

        # # 设置子图标题和网格
        # ax.set_title(Def.Band_Name[band_idx] + f' ({wl_start}-{wl_end} nm)',
        #              fontsize=10, fontweight='bold', pad=10)

        # 设置谱段标题
        ax.text(0.02, 0.1, Def.Fig_BandName[band_idx],
                transform=ax.transAxes,
                fontsize=10,
                fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # 设置网格
        ax.grid(True, which='major', linestyle='-',
                linewidth=0.5, alpha=0.7, color=COLOR_SCHEME['grid'])
        ax.grid(True, which='minor', linestyle=':',
                linewidth=0.3, alpha=0.5, color=COLOR_SCHEME['grid'])

        # 设置X轴范围
        ax.set_xlim(wl_start, wl_end)

        # 设置X轴刻度
        band_width = wl_end - wl_start
        if band_width <= 20:
            major_interval = 2
        elif band_width <= 30:
            major_interval = 5
        else:
            major_interval = 10

        ax.xaxis.set_major_locator(MultipleLocator(major_interval))
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴
        # ax.set_ylabel('Normalized Irradiance', fontsize=9)
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴范围，留出空间给图例
        y_min, y_max = np.min(photon_irradiance), np.max(photon_irradiance)
        ax.set_ylim(y_min * 0.8, y_max * 1.1)

        # # 为每个子图添加图例
        # ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    # 设置X轴标签（仅最后一个子图）
    axes[-1].set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')

    # 设置Y轴标签
    fig.text(0.04, 0.5,
             'Irradiance (10$^{21}$ photons·s$^{-1}$·m$^{-2}$·μm$^{-1}$)',
             va='center',
             rotation='vertical',
             fontsize=12,
             fontweight='bold')

    # 添加图例
    # 创建自定义图例
    handles = [
        Line2D([0], [0], color=COLOR_SCHEME['solar_spectrum'],
               lw=1.8, label='Solar Spectrum'),
        Line2D([0], [0], marker=MARKER_SCHEME['type2'], color='w',
               markerfacecolor=COLOR_SCHEME['type2_line'], markersize=6,
               label='SE < FWHM/20',
               markeredgecolor=COLOR_SCHEME['type2_line']),
        Line2D([0], [0], marker=MARKER_SCHEME['type0'], color='w',
               markerfacecolor=COLOR_SCHEME['type0_line'], markersize=6,
               label='SE > FWHM/10',
               markeredgecolor=COLOR_SCHEME['type0_line']),
        Line2D([0], [0], marker=MARKER_SCHEME['type1'], color='w',
               markerfacecolor=COLOR_SCHEME['type1_line'], markersize=6,
               label='FWHM/20 < SE < FWHM/10',
               markeredgecolor=COLOR_SCHEME['type1_line']),
        # Line2D([0], [0], color=COLOR_SCHEME['type0_line'], lw=0.7,
        #        linestyle=(0, (5, 2)), label='Absorption line position')
    ]

    fig.legend(handles=handles,
               loc='lower right',
               ncol=2,
               edgecolor='gray',
               bbox_to_anchor=(0.95, 0.001),
               frameon=True,
               fancybox=True,
               fontsize=9)

    # 添加子图编号
    for i, ax in enumerate(axes):
        ax.text(0.98, 0.95, f'({chr(97 + i)})',  # (a), (b), (c), (d)
                transform=ax.transAxes,
                fontsize=11,
                fontweight='bold',
                verticalalignment='top',
                horizontalalignment='right')

    # # 添加图形总标题
    # fig.suptitle('Solar Fraunhofer Lines for On-Orbit Wavelength Calibration\n'
    #              'Classification by System Error Levels',
    #              fontsize=12, fontweight='bold', y=0.98)

    plt.show()

    if IsSaveFlag:
        fig.savefig(SaveRootPath + '四谱段吸收线_系统误差分类.png', dpi=300, bbox_inches='tight')

    return fig, axes


# 主绘图函数：四谱段夫朗禾费吸收峰位置示意图（随机分类）
def all_frhf_Random_error(rm_frhf_data=None):
    """
    绘制四个谱段的夫朗禾费吸收线随机误差分类示意图

    参数:
        rm_frhf_data: 随机误差分类吸收线数据
    """

    # 创建图形和子图
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=False)
    plt.subplots_adjust(hspace=0.25, left=0.1, right=0.95, top=0.95, bottom=0.08)

    # 学术严谨配色方案 - 使用科学出版常用的配色
    COLOR_SCHEME = {
        'solar_spectrum': '#2E4053',  # 深蓝 - 太阳光谱（Nature/Science常用深蓝色）  #2E4053 '#003f5c'
        'type0_line': '#2f4b7c',  # 蓝紫色 - 高质量吸收线
        'type1_line': '#665191',  # 紫色 - 低质量吸收线
        'type2_line': '#a05195',  # 紫红色 - 中等质量吸收线
        'grid': '#D5D8DC',  # 浅灰色网格
        'background': '#f5f7fa'  # 极浅蓝灰背景
    }

    # 学术严谨标记方案
    MARKER_SCHEME = {
        'type0': 'D',  # 菱形 - 高质量（最稳定）
        'type1': '^',  # 上三角形 - 低质量
        'type2': 's',  # 正方形 - 中等质量
    }

    MARKER_SIZE = 30  # 标记大小

    # 绘制每个谱段
    for band_idx in range(4):
        ax = axes[band_idx]
        # 获取太阳光谱数据
        spectrum_data = get_solar_data(band_idx)
        m_wavelengths = spectrum_data['solar_wl']
        m_irradiance = spectrum_data['solar_irrad']

        # 谱段波长范围
        wl_start = Def.Wl_Beg_List[band_idx]
        wl_end = wl_start + Def.Seg_W_List[band_idx]

        # 提取当前谱段数据
        irrad_photons = scia.irrad_photon(m_wavelengths, m_irradiance)
        idx_beg = m_math.find_closest(m_wavelengths, wl_start)
        idx_end = m_math.find_closest(m_wavelengths, wl_end)

        # 扩展边界用于显示
        wavelengths = m_wavelengths[idx_beg - 20: idx_end + 20]
        photon_irradiance = irrad_photons[idx_beg - 20: idx_end + 20]
        photon_irradiance = np.array(photon_irradiance) / 1e21  # 归一化

        # 获取当前谱段的系统误差分类吸收线
        frhf_type0 = rm_frhf_data[band_idx][0]  # 系统误差 < FWHM/20
        frhf_type1 = rm_frhf_data[band_idx][1]  # FWHM/10 > 系统误差 > FWHM/20
        frhf_type2 = rm_frhf_data[band_idx][2]  # 系统误差 > FWHM/10

        # 设置子图背景色
        # ax.set_facecolor(COLOR_SCHEME['background'])

        # 绘制太阳光谱曲线
        ax.plot(wavelengths, photon_irradiance,
                color=COLOR_SCHEME['solar_spectrum'],
                linewidth=0.8,
                alpha=0.9,
                label='Solar spectrum',
                zorder=1)

        # 标记类型2吸收线（高质量）
        type2_handled = False
        for frhf_wl in frhf_type2:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'RE < FWHM/10' if not type2_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type2_line'],
                               marker=MARKER_SCHEME['type2'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type2_handled = True

        # 标记类型0吸收线（低质量）
        type0_handled = False
        for frhf_wl in frhf_type0:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'RE > FWHM/10' if not type0_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type0_line'],
                               marker=MARKER_SCHEME['type0'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type0_handled = True

        # 标记类型1吸收线（中等质量）
        type1_handled = False
        for frhf_wl in frhf_type1:
            if wl_start <= frhf_wl <= wl_end:
                idx = m_math.find_closest(wavelengths, frhf_wl)
                if 0 <= idx < len(wavelengths):
                    # 标记吸收线位置
                    label = 'RE(Corrected) < FWHM/10' if not type1_handled else ''
                    ax.scatter(frhf_wl, photon_irradiance[idx],
                               color=COLOR_SCHEME['type1_line'],
                               marker=MARKER_SCHEME['type1'],
                               s=MARKER_SIZE,
                               edgecolors='white',
                               linewidths=0.8,
                               zorder=3,
                               label=label)
                    type1_handled = True

        # # 设置子图标题和网格
        # ax.set_title(Def.Band_Name[band_idx] + f' ({wl_start}-{wl_end} nm)',
        #              fontsize=10, fontweight='bold', pad=10)

        # 设置谱段标题
        ax.text(0.02, 0.1, Def.Fig_BandName[band_idx],
                transform=ax.transAxes,
                fontsize=10,
                fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # 设置网格
        ax.grid(True, which='major', linestyle='-',
                linewidth=0.5, alpha=0.7, color=COLOR_SCHEME['grid'])
        ax.grid(True, which='minor', linestyle=':',
                linewidth=0.3, alpha=0.5, color=COLOR_SCHEME['grid'])

        # 设置X轴范围
        ax.set_xlim(wl_start, wl_end)

        # 设置X轴刻度
        band_width = wl_end - wl_start
        if band_width <= 20:
            major_interval = 2
        elif band_width <= 30:
            major_interval = 5
        else:
            major_interval = 10

        ax.xaxis.set_major_locator(MultipleLocator(major_interval))
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴
        # ax.set_ylabel('Normalized Irradiance', fontsize=9)
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴范围，留出空间给图例
        y_min, y_max = np.min(photon_irradiance), np.max(photon_irradiance)
        ax.set_ylim(y_min * 0.8, y_max * 1.1)

        # # 为每个子图添加图例
        # ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    # 设置X轴标签（仅最后一个子图）
    axes[-1].set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')

    # 设置Y轴标签
    fig.text(0.04, 0.5,
             'Irradiance (10$^{21}$ photons·s$^{-1}$·m$^{-2}$·μm$^{-1}$)',
             va='center',
             rotation='vertical',
             fontsize=12,
             fontweight='bold')

    # 添加图例
    # 创建自定义图例
    handles = [
        Line2D([0], [0], color=COLOR_SCHEME['solar_spectrum'],
               lw=1.8, label='Solar Spectrum'),
        Line2D([0], [0], marker=MARKER_SCHEME['type1'], color='w',
               markerfacecolor=COLOR_SCHEME['type1_line'], markersize=6,
               label='RE (Corrected) < FWHM/10',
               markeredgecolor=COLOR_SCHEME['type1_line']),
        Line2D([0], [0], marker=MARKER_SCHEME['type2'], color='w',
               markerfacecolor=COLOR_SCHEME['type2_line'], markersize=6,
               label='RE < FWHM/10',
               markeredgecolor=COLOR_SCHEME['type2_line']),
        Line2D([0], [0], marker=MARKER_SCHEME['type0'], color='w',
               markerfacecolor=COLOR_SCHEME['type0_line'], markersize=6,
               label='RE (Corrected) > FWHM/10',
               markeredgecolor=COLOR_SCHEME['type0_line']),

        # Line2D([0], [0], color=COLOR_SCHEME['type0_line'], lw=0.7,
        #        linestyle=(0, (5, 2)), label='Absorption line position')
    ]

    fig.legend(handles=handles,
               loc='lower right',
               ncol=2,
               edgecolor='gray',
               bbox_to_anchor=(0.96, 0.0001),
               frameon=True,
               fancybox=True,
               fontsize=8.3)

    # 添加子图编号
    for i, ax in enumerate(axes):
        ax.text(0.98, 0.95, f'({chr(97 + i)})',  # (a), (b), (c), (d)
                transform=ax.transAxes,
                fontsize=11,
                fontweight='bold',
                verticalalignment='top',
                horizontalalignment='right')

    # # 添加图形总标题
    # fig.suptitle('Solar Fraunhofer Lines for On-Orbit Wavelength Calibration\n'
    #              'Classification by System Error Levels',
    #              fontsize=12, fontweight='bold', y=0.98)
    plt.show()

    if IsSaveFlag:
        fig.savefig(SaveRootPath + '四谱段吸收线_随机误差分类.png', dpi=300, bbox_inches='tight')
    plt.show()

    return fig, axes


# 谱段夫郎禾费吸收峰位置示意图 (增加随机测量误差后)
def all_frhf_position_Rm():
    # 定义颜色和标记
    COLORS = {
        'solar_spectrum': '#2E4053',  # 深蓝灰色，更符合学术图表
        'available_line': '#E74C3C',  # 红色，用于可用吸收线
        'grid': '#D5D8DC',  # 浅灰色网格
    }

    MARKERS = {
        'available': 'o',  # 圆形
    }

    # 谱段名称
    BAND_NAMES = Def.Band_Name

    # 加载数据
    # 可用于波长定标的吸收线
    Frhf_ABO22 = get_frhf('./solar/Kurucz/ABO2_frhf_position.csv', 2)
    Frhf_WCO22 = get_frhf('./solar/Kurucz/WCO2_frhf_position.csv', 2)
    Frhf_SCO22 = get_frhf('./solar/Kurucz/SCO2_frhf_position.csv', 2)
    Frhf_CH42 = get_frhf('./solar/Kurucz/CH4_frhf_position.csv', 2)

    Frhf_all2 = [Frhf_ABO22, Frhf_WCO22, Frhf_SCO22, Frhf_CH42]

    # 绘制每个谱段
    for band_idx in range(4):
        # 创建图形，优化子图布局
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.subplots_adjust(left=0.12, right=0.95,
                            top=0.92, bottom=0.12)
        # ax = axes[1]

        # 获取太阳光谱数据
        data_dict = get_solar_data(band_idx)
        solar_wl = data_dict["solar_wl"]
        solar_irrad = data_dict["solar_irrad"]

        # 当前谱段的吸收线
        Frhf_available = Frhf_all2[band_idx]

        # 谱段波长范围
        wl_beg = Def.Wl_Beg_List[band_idx]
        wl_end = wl_beg + Def.Seg_W_List[band_idx]

        # 卷积计算当前谱段太阳光谱数据
        N_sr_u = Def.N_Sr_Cal[band_idx]
        ilsN_u = Def.ILS_N_Cal[band_idx]
        FWHM_u = Def.FWHM_Cal_List[band_idx]
        Seg_u = Def.Seg_W_Cal_List[band_idx]
        del_u = Def.Del_Wl_List[band_idx]
        res_u = Def.Res_List[band_idx]
        snr_s = Def.SNR_List_Cal[band_idx]
        uncertainty_u = Def.Uncertainty_Cal[band_idx]

        # 全谱段光谱维中心波长位置矩阵
        [wl_idex, wl_sample_list, wl_idex_01res, wl_sample_list_01res] = \
            simu_sample_wl(wl_beg, FWHM_u, N_sr_u, Seg_u)
        # ILS
        c = FWHM_u / (2 * pow(2 * math.log(2, math.e), 0.5))
        x = np.arange(-del_u, del_u + res_u, res_u)
        ils = m_ils.super_gaussian(x, [1, 0, c, ilsN_u])

        # 全谱段分析
        irrad_p = scia.irrad_photon(solar_wl, solar_irrad)  # 太阳辐照度转换为光子能量形式
        rad_v = scia.rad_view(irrad_p, band_idx)  # 考虑仪器观测参数
        irrad_conv = m_solar.ils_convolution1(ils, x, wl_sample_list, solar_wl, rad_v, res_u)  # ILS卷积
        # irrad_dn = scia.int_dn(wl_sample_list, irrad_conv, m_band)  # AD量化
        irrad_dn_n = m_math.gaussian_noise(irrad_conv, snr_s)  # 增加高斯随机噪声
        irrad_dn_u = m_math.uncertainty(irrad_dn_n, uncertainty_u)  # 增加辐射定标不确定度
        irrad_dn_u = np.array(irrad_dn_u) / 1e21  # 归一化

        plt_spectrum = irrad_dn_u
        # 绘制太阳光谱
        ax.plot(wl_sample_list, plt_spectrum,
                # '.-',
                color=COLORS['solar_spectrum'],
                linewidth=0.8,
                markersize=1,
                alpha=0.9,
                label='Simulated Sun-viewing Spectrum')

        # 标记可用吸收线
        for frhf_wl in Frhf_available:
            idx = m_math.find_closest(wl_sample_list, frhf_wl)
            if idx != -1:
                # 标记吸收线位置
                ax.scatter(wl_sample_list[idx], plt_spectrum[idx],
                           color=COLORS['available_line'],
                           marker=MARKERS['available'],
                           s=20,  # 点的大小
                           edgecolors='white',
                           linewidths=0.5,
                           zorder=5,
                           label='Available lines' if idx == 0 else "")
        # 设置谱段标题
        ax.text(0.02, 0.95, Def.Fig_BandName[band_idx],
                transform=ax.transAxes,
                fontsize=10,
                fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # 设置网格
        ax.grid(True, which='major', linestyle='-', linewidth=0.3, alpha=0.5)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.2, alpha=0.3)

        # 设置刻度
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置Y轴范围，留出空间给图例
        y_min, y_max = np.min(plt_spectrum), np.max(plt_spectrum)
        ax.set_ylim(y_min * 0.8, y_max * 1.1)

        # 设置X轴标签
        ax.set_xlabel('Wavelength (nm)', fontsize=11, fontweight='bold')

        # 设置Y轴标签
        ax.set_ylabel('Radiance (10$^{21}$ photons·s$^{-1}$·m$^{-2}$·μm$^{-1}$)',
                      fontsize=11, fontweight='bold')

        # 添加图例
        # 创建自定义图例
        legend_elements = [
            Line2D([0], [0], color=COLORS['solar_spectrum'], lw=1, label='Simulated Sun-viewing Spectrum'),
            Line2D([0], [0], marker=MARKERS['available'], color='w',
                   markerfacecolor=COLORS['available_line'], markersize=8,
                   label='Fraunhofer Lines', markeredgecolor=COLORS['available_line']),
        ]

        ax.legend(handles=legend_elements,
                  loc='best',
                  frameon=True,
                  fancybox=True,
                  fontsize=9)

        # # 添加总标题
        # ax.set_title('Solar Fraunhofer Lines for On-Orbit Wavelength Calibration',
        #              fontsize=12,
        #              fontweight='bold',
        #              pad=15)

        if IsSaveFlag:
            fig.savefig(SaveRootPath + f'{Def.Fig_BandName[band_idx]}吸收线_增加随机误差.png', dpi=300,
                        bbox_inches='tight')
        plt.show()


# 四种拟合方式四谱段各夫朗禾费吸收点处拟合误差随波长偏移量的变化
def offset_by_Wldeviation(band_idx):
    """
    分析四种寻峰方式的寻峰误差随波长偏移量的变化情况

    参数:
        band_idx: 谱段索引 (0-3)
    """

    # 获取当前谱段参数
    Frhf_band = get_typical_frhf(band_idx)
    FWHM = Def.FWHM_Cal_List[band_idx]
    ILS_n = Def.ILS_N_Cal[band_idx]
    Nsr = Def.N_Sr_Cal[band_idx]
    band_name = Def.Band_Name[band_idx]

    # 拟合方式名称和ID
    type_offset_id = [2, 7, 8, 9]
    type_offset_name = type_offset_name = ['Gaussian Fit', 'Cubic Spline', 'Centroid', 'Super-Gaussian Fit']
    type_offset_short = ['Gauss', 'Cubic', 'Centroid', 'SuperGauss']

    # 颜色方案 - 学术风格
    COLOR_SCHEME = {
        'data_points': '#1f77b4',  # 蓝色 - 数据点
        'mean_line': '#d62728',  # 红色 - 平均值线
        'grid': '#e0e0e0',  # 浅灰色网格
        'background': '#f8f9fa'  # 极浅背景
    }

    # 标记样式
    MARKER_SCHEME = {
        'data': 'o',  # 圆形数据点
    }

    # 对每个夫朗禾费吸收点进行分析
    for i, frhf_point in enumerate(Frhf_band):
        # 创建图形，每个吸收点一个图形，包含2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
        plt.subplots_adjust(hspace=0.25, wspace=0.2, left=0.1, right=0.95, top=0.92, bottom=0.1)

        # 设置整个图形的背景色
        fig.patch.set_facecolor('#ffffff')

        # 分析每种拟合方式
        min_error = 0.0
        for fit_idx in range(4):
            # 计算当前子图的位置
            ax_row = fit_idx // 2
            ax_col = fit_idx % 2
            ax = axes[ax_row, ax_col]

            # 设置子图背景色
            ax.set_facecolor(COLOR_SCHEME['background'])

            # 数据读取
            folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\'. \
                format(band_name, FWHM, Nsr, ILS_n)
            filename = r'FWHM{}_Frhf{}.csv'.format(FWHM, frhf_point)
            print(folder_name + filename)
            df_frhf_peak = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[0], header=None,
                                          encoding='utf-8')
            df_offset = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[type_offset_id[fit_idx]],
                                       header=None, encoding='utf-8')
            offset0 = df_offset.values
            if fit_idx in [1, 2]:
                offset0 = offset0 - df_frhf_peak
            # offset0 = np.abs(offset0.reshape(-1))
            df_nearwl = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[4],
                                       header=None, encoding='utf-8')
            nearwl0 = df_nearwl.values
            nearwl0 = nearwl0.reshape(-1)
            nearwl0 = (nearwl0 - frhf_point) * 1e3  # 转换为pm

            # 计算统计量
            mean_offset = float(np.mean(offset0))
            std_offset = float(np.std(offset0))
            max_error = float(np.max(np.abs(offset0 - mean_offset)))
            min_error = float(np.min([np.min(offset0), min_error]))

            # 绘制数据点
            ax.scatter(nearwl0, offset0,
                       color=COLOR_SCHEME['data_points'],
                       marker=MARKER_SCHEME['data'],
                       s=25,
                       alpha=0.7,
                       edgecolors='white',
                       linewidths=0.5,
                       label='Fitting Residual',
                       zorder=3)

            # 绘制平均值线
            ax.axhline(y=mean_offset,
                       color=COLOR_SCHEME['mean_line'],
                       linestyle='--',
                       linewidth=1.2,
                       alpha=0.8,
                       label=f'Mean: {mean_offset:.2e} nm',
                       zorder=2)

            # 绘制±1σ范围
            ax.fill_between([min(nearwl0), max(nearwl0)],
                            mean_offset - std_offset,
                            mean_offset + std_offset,
                            color=COLOR_SCHEME['mean_line'],
                            alpha=0.15,
                            label=f'±1σ: {std_offset:.2e} nm')

            # 设置子图标题
            ax.set_title(f'{type_offset_name[fit_idx]}',
                         fontsize=12,
                         fontweight='bold',
                         pad=8)

            # # 添加统计信息文本
            # stats_text = f'Mean: {mean_offset:.2e} nm\nStd: {std_offset:.2e} nm\nMax error: {max_error:.2e} nm'
            # ax.text(0.05, 0.95, stats_text,
            #         transform=ax.transAxes,
            #         fontsize=9,
            #         verticalalignment='top',
            #         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

            # 设置网格
            ax.grid(True, which='major', linestyle='-',
                    linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'])
            ax.grid(True, which='minor', linestyle=':',
                    linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'])

            # 设置X轴
            ax.set_xlim(min(nearwl0), max(nearwl0))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))

            # 设置Y轴格式
            if fit_idx == 3:
                ax.set_ylim(min_error - 5e-4, None)
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))

            # 科学计数法格式
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

            # 设置刻度参数
            ax.tick_params(axis='both', which='major', length=4, width=0.8)
            ax.tick_params(axis='both', which='minor', length=2, width=0.5)

            # 添加图例
            ax.legend(loc='lower right', fontsize=9, framealpha=0.9, edgecolor='gray')

        # 设置公共X轴标签
        fig.text(0.5, 0.04,
                 'Relative Wavelength Shift (pm)',
                 ha='center',
                 fontsize=12,
                 fontweight='bold')

        # 设置公共Y轴标签
        fig.text(0.04, 0.5,
                 'Fitting Residual (nm)',
                 va='center',
                 rotation='vertical',
                 fontsize=12,
                 fontweight='bold')

        # 添加图形总标题
        fig.suptitle(f'{Def.Fig_BandName[band_idx]}: Fraunhofer Line {frhf_point:.2f} nm\n',
                     fontsize=15,
                     fontweight='bold',
                     y=0.92)

        # 添加子图编号
        for fit_idx in range(4):
            ax_row = fit_idx // 2
            ax_col = fit_idx % 2
            ax = axes[ax_row, ax_col]
            ax.text(0.02, 0.1, f'({chr(97 + fit_idx)})',
                    transform=ax.transAxes,
                    fontsize=10,
                    fontweight='bold',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              alpha=0.9, edgecolor='gray', linewidth=0.5))

        # 调整布局
        plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])

        # 保存图形
        if IsSaveFlag:
            if not os.path.exists(SaveRootPath + '拟合误差随波长变化_四种拟合方式'):
                os.makedirs(SaveRootPath + '拟合误差随波长变化_四种拟合方式')
            plt.savefig(
                SaveRootPath + '拟合误差随波长变化_四种拟合方式\\' + f'{Def.Fig_BandName[band_idx]}_{frhf_point:.2f}.png',
                dpi=300, bbox_inches='tight', facecolor='white')

        # plt.show()
        plt.close()


# 四种拟合方式四谱段各夫朗禾费吸收点处拟合误差随波长偏移量的变化 (逐点逐方式)
def offset_by_Wldeviation_sigle(band_idx):
    """
    分析四种寻峰方式的寻峰误差随波长偏移量的变化情况(逐点逐方式)

    参数:
        band_idx: 谱段索引 (0-3)
    """

    # 获取当前谱段参数
    Frhf_band = get_typical_frhf(band_idx)
    FWHM = Def.FWHM_Cal_List[band_idx]
    ILS_n = Def.ILS_N_Cal[band_idx]
    Nsr = Def.N_Sr_Cal[band_idx]
    band_name = Def.Band_Name[band_idx]
    sample_res = Def.Res_List[band_idx]

    # 拟合方式名称和ID
    type_offset_id = [2, 7, 8, 9]
    type_offset_name = ['Gaussian Fit', 'Cubic Spline', 'Centroid', 'Super-Gaussian Fit']
    type_offset_short = ['Gauss', 'Cubic', 'Centroid', 'SuperGauss']

    # 颜色方案 - 学术风格
    COLOR_SCHEME = {
        'data_points': '#1f77b4',  # 蓝色 - 数据点
        'mean_line': '#d62728',  # 红色 - 平均值线
        'grid': '#e0e0e0',  # 浅灰色网格
        'background': '#f8f9fa'  # 极浅背景
    }

    # 标记样式
    MARKER_SCHEME = {
        'data': 'o',  # 圆形数据点
    }

    # 对每个夫朗禾费吸收点进行分析
    for i, frhf_point in enumerate(Frhf_band):
        # 分析每种拟合方式
        for fit_idx in range(1):
            # 创建图形，每个吸收点一个图形，包含2x2子图
            fig, ax = plt.subplots(figsize=(6, 4))
            # plt.subplots_adjust(hspace=0.25, wspace=0.2, left=0.1, right=0.95, top=0.92, bottom=0.1)

            # 设置整个图形的背景色
            fig.patch.set_facecolor('#ffffff')

            # 设置子图背景色
            ax.set_facecolor(COLOR_SCHEME['background'])

            # 数据读取
            folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\'. \
                format(band_name, FWHM, Nsr, ILS_n)
            filename = r'FWHM{}_Frhf{}.csv'.format(FWHM, frhf_point)
            print(folder_name + filename)
            df_frhf_peak = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[0], header=None,
                                          encoding='utf-8')
            df_offset = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[type_offset_id[fit_idx]],
                                       header=None, encoding='utf-8')
            offset0 = df_offset.values
            if fit_idx in [1, 2]:
                offset0 = offset0 - df_frhf_peak
            # offset0 = np.abs(offset0.reshape(-1))
            # df_nearwl = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[4],
            #                            header=None, encoding='utf-8')
            # nearwl0 = df_nearwl.values
            # nearwl0 = nearwl0.reshape(-1)
            # # nearwl0 = nearwl0 - frhf_point
            # nearwl0 = (nearwl0 - frhf_point) * 1e3  # 转换为pm

            wl_offset = np.arange(-int(FWHM / Nsr / sample_res), int(FWHM / Nsr / sample_res), 1)
            nearwl0 = wl_offset * sample_res * 1e3
            print(len(offset0), len(nearwl0))

            # 计算统计量
            mean_offset = float(np.mean(offset0))
            std_offset = float(np.std(offset0))
            max_error = float(np.max(np.abs(offset0 - mean_offset)))

            # 绘制数据点
            ax.scatter(nearwl0, offset0,
                       color=COLOR_SCHEME['data_points'],
                       marker=MARKER_SCHEME['data'],
                       s=25,
                       alpha=0.7,
                       edgecolors='white',
                       linewidths=0.5,
                       label='Fitting Residual',
                       zorder=3)

            # 绘制平均值线
            ax.axhline(y=mean_offset,
                       color=COLOR_SCHEME['mean_line'],
                       linestyle='--',
                       linewidth=1.2,
                       alpha=0.8,
                       label=f'Mean: {mean_offset:.2e} nm',
                       zorder=2)

            # 绘制±1σ范围
            ax.fill_between([min(nearwl0), max(nearwl0)],
                            mean_offset - std_offset,
                            mean_offset + std_offset,
                            color=COLOR_SCHEME['mean_line'],
                            alpha=0.15,
                            label=f'±1σ: {std_offset:.2e} nm')

            # ax.set_title(f'{type_offset_name[fit_idx]}',
            #              fontsize=12,
            #              fontweight='bold',
            #              pad=8)
            ax.set_title(f'{Def.Fig_BandName[band_idx]}: Fraunhofer Line @ {frhf_point:.4f} nm',
                         fontsize=12,
                         fontweight='bold',
                         pad=8)

            # 添加统计信息文本
            # stats_text = f'Mean: {mean_offset:.2e} nm\nStd: {std_offset:.2e} nm\nMax error: {max_error:.2e} nm'
            # ax.text(0.05, 0.95, stats_text,
            #         transform=ax.transAxes,
            #         fontsize=10,
            #         verticalalignment='top',
            #         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

            # 设置网格
            ax.grid(True, which='major', linestyle='-',
                    linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'])
            ax.grid(True, which='minor', linestyle=':',
                    linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'])

            # 设置X轴
            ax.set_xlim(min(nearwl0), max(nearwl0))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))

            # 设置Y轴格式
            ax.set_ylim(np.min(offset0) - 5e-4, np.max(offset0) + 5e-4)
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))

            # 科学计数法格式
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

            # 设置刻度参数
            ax.tick_params(axis='both', which='major', length=4, width=0.8)
            ax.tick_params(axis='both', which='minor', length=2, width=0.5)

            # 添加图例
            ax.legend(loc='lower right', fontsize=9, framealpha=0.9, edgecolor='gray')

            # 设置X轴标签
            ax.set_xlabel('Relative Wavelength Shift (pm)',
                          ha='center',
                          fontsize=11,
                          )

            # 设置Y轴标签
            ax.set_ylabel('Fitting Residual (nm)',
                          va='center',
                          rotation='vertical',
                          fontsize=11,
                          )

            # 调整布局
            plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])

            plt.savefig(
                SaveRootPath + f'拟合误差随波长变化_{Def.Fig_BandName[band_idx]}_{frhf_point:.2f}.png',
                dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            # plt.show()


# 四谱段典型吸收线拟合误差去除系统误差前后比对（合并图形）
def offset_RemoveSysError_combined():
    """
    比较四个谱段典型吸收线拟合误差去除系统误差前后的区别
    将校正前后数据合并到一个图形中显示，使用散点图形式

    返回:
        fig, axes: 合并后的图形和坐标轴
    """

    # 创建一个2x2的图形，包含四个谱段
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 将axes展平为一维数组，方便遍历
    axes_flat = axes.flatten()

    # 设置图形间距
    plt.subplots_adjust(wspace=0.25, hspace=0.4)

    # 学术严谨配色方案
    COLOR_SCHEME = {
        'before_correction': '#2E4053',  # 深蓝灰色 - 校正前
        'after_correction': '#28B463',  # 绿色 - 校正后
        'grid': '#D5D8DC',  # 浅灰色网格
        'background': '#F8F9F9',  # 极浅灰色背景
        'marker_edge': '#FFFFFF',  # 白色标记边框
        'connection_line': 'k',  # 紫色 - 连接线
        'zero_line': '#E74C3C',  # 红色 - 零线
        'fwhm_line': '#F39C12'  # 橙色 - FWHM/10线
    }

    # 标记样式
    MARKER_SCHEME = {
        'before': 'o',  # 圆形 - 校正前
        'after': '^'  # 方形 - 校正后
    }

    # 标记大小
    MARKER_SIZE = 50

    # 遍历四个谱段
    for band_idx in range(4):
        ax = axes_flat[band_idx]

        # 获取当前谱段参数
        # Frhf_band = get_solar_data(band_idx)["Frhf"]
        Frhf_band = get_typical_frhf(band_idx)
        FWHM = Def.FWHM_Cal_List[band_idx]
        ILS_n = Def.ILS_N_Cal[band_idx]
        Nsr = Def.N_Sr_Cal[band_idx]
        band_name = Def.Band_Name[band_idx]
        band_short_name = Def.Band_FullName[band_idx]

        # 准备存储数据
        offset0_aver_list = []  # 去除系统误差前的平均拟合误差
        offset_aver_list = []  # 去除系统误差后的平均拟合误差
        frhf_positions = []  # 夫朗禾费吸收线位置

        # 遍历当前谱段的每个夫朗禾费吸收线
        for i, frhf_i in enumerate(Frhf_band):
            # 读取偏移数据
            folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\' \
                .format(band_name, FWHM, Nsr, ILS_n)
            filename = r'FWHM{}_Frhf{}.csv'.format(FWHM, frhf_i)
            df_offset = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                       header=None, encoding='utf-8')
            offset0 = np.abs(df_offset.values.reshape(-1))

            # 计算统计量
            # 去除系统误差前的平均拟合误差（绝对值平均）
            offset0_aver = np.mean(np.abs(offset0))

            # 去除系统误差：减去平均值后取绝对值的平均值
            offset_corrected = offset0 - np.mean(offset0)
            offset_aver = np.max(np.abs(offset_corrected))

            # 存储数据
            offset0_aver_list.append(offset0_aver)
            offset_aver_list.append(offset_aver)
            frhf_positions.append(frhf_i)

        # 转换为numpy数组以便计算
        offset0_aver_array = np.array(offset0_aver_list)
        offset_aver_array = np.array(offset_aver_list)

        # 设置子图背景色
        ax.set_facecolor(COLOR_SCHEME['background'])

        # 创建x轴位置
        x_positions = np.arange(len(frhf_positions))

        # 绘制零线，帮助观察接近0的值
        ax.axhline(y=0, color=COLOR_SCHEME['zero_line'], linestyle='--',
                   linewidth=0.8, alpha=0.5, zorder=1)

        # 绘制FWHM/10阈值线
        ax.axhline(y=Def.FWHM_List[band_idx] / 10.0, color=COLOR_SCHEME['fwhm_line'],
                   linestyle='-.', linewidth=1.2, alpha=0.8, zorder=2,
                   label=f'FWHM/10: {Def.FWHM_List[band_idx] / 10.0:.3f} nm')

        # 绘制校正前的数据点
        ax.scatter(x_positions, offset0_aver_array,
                   color=COLOR_SCHEME['before_correction'],
                   marker=MARKER_SCHEME['before'],
                   s=MARKER_SIZE,
                   edgecolors=COLOR_SCHEME['marker_edge'],
                   linewidths=1.0,
                   alpha=0.99,
                   label='Uncorrected',
                   zorder=4)

        # 绘制校正后的数据点
        ax.scatter(x_positions, offset_aver_array,
                   color=COLOR_SCHEME['after_correction'],
                   marker=MARKER_SCHEME['after'],
                   s=MARKER_SIZE,
                   edgecolors=COLOR_SCHEME['marker_edge'],
                   linewidths=1.0,
                   alpha=0.7,
                   label='Corrected',
                   zorder=4)

        # 添加连接线，显示每个吸收线的改进
        for i in range(len(frhf_positions)):
            ax.plot([x_positions[i], x_positions[i]],
                    [offset0_aver_array[i], offset_aver_array[i]],
                    color=COLOR_SCHEME['connection_line'],
                    linewidth=0.8,
                    alpha=0.6,
                    linestyle='-',
                    zorder=3)

        # 设置子图标题
        ax.set_title(f'{band_short_name}\n', fontsize=13, fontweight='bold', pad=1)

        # 设置X轴
        ax.set_xlabel('Selected Fraunhofer Lines (nm)', fontsize=12, fontweight='bold')
        ax.set_xticks(x_positions)
        # 设置x轴标签为吸收线波长
        ax.set_xticklabels([f'{pos:.3f}' for pos in frhf_positions],
                           rotation=0, ha='center', fontsize=9)

        # 设置X轴范围
        ax.set_xlim(-0.5, len(frhf_positions) - 0.5)

        # 设置Y轴
        ax.set_ylabel('Mean Absolute Residual (nm)', fontsize=12, fontweight='bold')

        # 设置Y轴范围，确保接近0的值清晰可见
        max_error = max(offset0_aver_array.max(), offset_aver_array.max())
        min_error = min(offset0_aver_array.min(), offset_aver_array.min())

        y_max = max_error * 1.2
        if y_max < FWHM / 10.0:
            y_max = FWHM / 10.0 + 5e-4

        # 如果校正后的值接近0，我们确保y轴下限为负值，以便零线清晰可见
        y_min = -0.05 * y_max
        ax.set_ylim(y_min, y_max)

        # 使用科学计数法格式化y轴，确保小数值清晰
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

        # 设置网格
        ax.grid(True, which='major', linestyle='-',
                linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'], axis='y')
        ax.grid(True, which='minor', linestyle=':',
                linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'], axis='y')

        # 添加次要刻度
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))

        # 设置刻度参数
        ax.tick_params(axis='both', which='major', length=4, width=0.8)
        ax.tick_params(axis='both', which='minor', length=2, width=0.5)

        # 添加图例
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9, edgecolor='gray')

        # 为每个子图添加编号
        ax.text(0.95, 0.98, f'({chr(97 + band_idx)})',
                transform=ax.transAxes,
                fontsize=11,
                fontweight='bold',
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                          alpha=0.9, edgecolor='gray', linewidth=0.5))

        # 为每个数据点添加数值标签
        if len(frhf_positions) <= 10:
            for i, (x, y_before, y_after) in enumerate(zip(x_positions, offset0_aver_array, offset_aver_array)):
                # 校正前数值标签
                ax.text(x, y_before + 0.02 * y_max, f'{y_before:.1e}',
                        fontsize=10, ha='center', va='bottom', color=COLOR_SCHEME['before_correction'])
                # 校正后数值标签
                ax.text(x, y_after - 0.02 * y_max, f'{y_after:.1e}',
                        fontsize=10, ha='center', va='top', color=COLOR_SCHEME['after_correction'])

    # # 设置图形总标题
    # fig.suptitle('Comparison of Fitting Error Before and After Systematic Error Correction\n'
    #              'Four Spectral Bands Analysis (Scatter Plot)',
    #              fontsize=12, fontweight='bold', y=0.98)

    # 调整布局
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 保存图形
    if IsSaveFlag:
        fig.savefig(SaveRootPath + '四谱段拟合误差_去除系统误差前后.png', dpi=300, bbox_inches='tight',
                    facecolor='white')

    plt.show()
    return fig, axes


# 四谱段典型吸收线拟合误差去除系统误差前后比对 (去除前后比较)
def offset_RemoveSysError():
    """
    比较四个谱段典型吸收线拟合误差去除系统误差前后的区别

    返回:
        fig0, ax0: 去除系统误差前的图形和坐标轴
        fig1, ax1: 去除系统误差后的图形和坐标轴
    """

    # 创建两个图形，分别用于去除系统误差前后的比较
    # 调整图形大小，使水平排列更合理
    fig0, ax0 = plt.subplots(1, 4, figsize=(16, 4))
    fig1, ax1 = plt.subplots(1, 4, figsize=(16, 4))

    # 设置图形间距
    plt.subplots_adjust(wspace=0.3, hspace=0.4)

    # 学术严谨配色方案
    COLOR_SCHEME = {
        'before_correction': '#2E4053',  # 深蓝灰色 - 校正前
        'after_correction': '#28B463',  # 绿色 - 校正后
        'grid': '#D5D8DC',  # 浅灰色网格
        'background': '#F8F9F9',  # 极浅灰色背景
        'marker_edge': '#FFFFFF'  # 白色标记边框
    }

    # 标记样式
    MARKER_SCHEME = {
        'before': 'o',  # 圆形 - 校正前
        'after': 's'  # 方形 - 校正后
    }

    # 遍历四个谱段
    for band_idx in range(4):
        # 获取当前谱段参数
        Frhf_band = get_typical_frhf(band_idx)
        FWHM = Def.FWHM_Cal_List[band_idx]
        ILS_n = Def.ILS_N_Cal[band_idx]
        Nsr = Def.N_Sr_Cal[band_idx]
        band_name = Def.Band_Name[band_idx]

        # 准备存储数据
        offset0_aver_list = []  # 去除系统误差前的平均拟合误差
        offset_aver_list = []  # 去除系统误差后的平均拟合误差
        frhf_positions = []  # 夫朗禾费吸收线位置

        # 遍历当前谱段的每个夫朗禾费吸收线
        for i, frhf_i in enumerate(Frhf_band):
            # 读取偏移数据
            folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\' \
                .format(band_name, FWHM, Nsr, ILS_n)
            filename = r'FWHM{}_Frhf{}.csv'.format(FWHM, frhf_i)
            df_offset = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                       header=None, encoding='utf-8')
            offset0 = np.abs(df_offset.values.reshape(-1))

            # 计算统计量
            # 去除系统误差前的平均拟合误差（绝对值平均）
            offset0_aver = np.mean(np.abs(offset0))

            # 去除系统误差：减去平均值后取绝对值的平均值
            offset_corrected = offset0 - np.mean(offset0)
            offset_aver = np.max(np.abs(offset_corrected))

            # 存储数据
            offset0_aver_list.append(offset0_aver)
            offset_aver_list.append(offset_aver)
            frhf_positions.append(frhf_i)

        # 转换为numpy数组以便计算
        offset0_aver_array = np.array(offset0_aver_list)
        offset_aver_array = np.array(offset_aver_list)

        # 设置子图背景色
        ax0[band_idx].set_facecolor(COLOR_SCHEME['background'])
        ax1[band_idx].set_facecolor(COLOR_SCHEME['background'])

        # 绘制去除系统误差前的数据
        ax0[band_idx].scatter(range(len(frhf_positions)), offset0_aver_array,
                              color=COLOR_SCHEME['before_correction'],
                              marker=MARKER_SCHEME['before'],
                              s=80,
                              edgecolors=COLOR_SCHEME['marker_edge'],
                              linewidths=1.0,
                              zorder=3,
                              label='Uncorrected')

        # 绘制去除系统误差后的数据
        ax1[band_idx].scatter(range(len(frhf_positions)), offset_aver_array,
                              color=COLOR_SCHEME['after_correction'],
                              marker=MARKER_SCHEME['after'],
                              s=80,
                              edgecolors=COLOR_SCHEME['marker_edge'],
                              linewidths=1.0,
                              zorder=3,
                              label='Corrected')

        # 添加连接线，显示每个吸收线的改进
        for i in range(len(frhf_positions)):
            ax0[band_idx].plot([i, i], [0, offset0_aver_array[i]],
                               color=COLOR_SCHEME['before_correction'],
                               linewidth=0.8,
                               alpha=0.5,
                               zorder=2)
            ax1[band_idx].plot([i, i], [0, offset_aver_array[i]],
                               color=COLOR_SCHEME['after_correction'],
                               linewidth=0.8,
                               alpha=0.5,
                               zorder=2)

        # 计算改进百分比
        improvement_percent = ((np.mean(offset0_aver_array) - np.mean(offset_aver_array)) /
                               np.mean(offset0_aver_array) * 100)

        # 设置子图标题
        ax0[band_idx].set_title(f'{Def.Band_FullName[band_idx]}\nFWHM={FWHM} nm',
                                fontsize=11, fontweight='bold', pad=10)
        ax1[band_idx].set_title(f'{Def.Band_FullName[band_idx]}\nImprovement: {improvement_percent:.1f}%',
                                fontsize=11, fontweight='bold', pad=10)

        # 设置X轴
        ax0[band_idx].set_xlabel('Fraunhofer line index', fontsize=10, fontweight='bold')
        ax0[band_idx].set_xticks(range(len(frhf_positions)))
        ax0[band_idx].set_xticklabels([f'{pos:.2f}' for pos in frhf_positions],
                                      rotation=0, fontsize=8)

        ax1[band_idx].set_xlabel('Selected Fraunhofer Lines (nm)', fontsize=10, fontweight='bold')
        ax1[band_idx].set_xticks(range(len(frhf_positions)))
        ax1[band_idx].set_xticklabels([f'{pos:.2f}' for pos in frhf_positions],
                                      rotation=0, fontsize=8)

        # 设置Y轴
        ax0[band_idx].set_ylabel('Mean Absolute Residual (nm)', fontsize=10, fontweight='bold')
        ax1[band_idx].set_ylabel('Mean Absolute Residual (nm)', fontsize=10, fontweight='bold')

        # 设置Y轴范围为统一，便于比较
        max_error = max(np.max(offset0_aver_array), np.max(offset_aver_array))
        y_max = max_error * 1.2

        ax0[band_idx].set_ylim(0, y_max)
        ax1[band_idx].set_ylim(0, y_max)

        # 设置网格
        for ax in [ax0[band_idx], ax1[band_idx]]:
            ax.grid(True, which='major', linestyle='-',
                    linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'])
            ax.grid(True, which='minor', linestyle=':',
                    linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'])

            # 添加次要刻度
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))

            # 设置刻度参数
            ax.tick_params(axis='both', which='major', length=4, width=0.8)
            ax.tick_params(axis='both', which='minor', length=2, width=0.5)

            # 添加图例
            ax.legend(loc='upper right', fontsize=9, framealpha=0.9, edgecolor='gray')

        # 在第一个子图添加统计信息
        if band_idx != -1:
            stats_text_before = f'Mean: {np.mean(offset0_aver_array):.2e} nm\n' \
                                f'Std: {np.std(offset0_aver_array):.2e} nm'
            stats_text_after = f'Mean: {np.mean(offset_aver_array):.2e} nm\n' \
                               f'Std: {np.std(offset_aver_array):.2e} nm'

            ax0[band_idx].text(0.05, 0.95, stats_text_before,
                               transform=ax0[band_idx].transAxes,
                               fontsize=9,
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='white',
                                         alpha=0.9, edgecolor='gray', linewidth=0.5))

            ax1[band_idx].text(0.05, 0.95, stats_text_after,
                               transform=ax1[band_idx].transAxes,
                               fontsize=9,
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='white',
                                         alpha=0.9, edgecolor='gray', linewidth=0.5))

    # # 设置图形总标题
    # fig0.suptitle('Fitting Error Before Systematic Error Correction\n' \
    #               'Four Spectral Bands Comparison',
    #               fontsize=12, fontweight='bold', y=1.02)

    # 调整布局
    fig0.tight_layout(rect=[0, 0, 1, 0.95])
    fig1.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存图形
    if IsSaveFlag:
        fig0.savefig(SaveRootPath + '四谱段拟合误差_去除系统误差前.png', dpi=300, bbox_inches='tight',
                     facecolor='white')
        fig1.savefig(SaveRootPath + '四谱段拟合误差_去除系统误差后.png', dpi=300, bbox_inches='tight',
                     facecolor='white')

    plt.show()

    # # 保存图形
    # fig0.savefig(f'{output_dir}/fitting_error_before_correction.png',
    #              dpi=300, bbox_inches='tight', facecolor='white')
    # fig1.savefig(f'{output_dir}/fitting_error_after_correction.png',
    #              dpi=300, bbox_inches='tight', facecolor='white')
    # print(f"Figures saved to {output_dir}")

    return fig0, ax0, fig1, ax1


# 四谱段拟合误差(四种拟合方式)去除系统误差前/后最大误差比对
def offset_PeakSeek_Algorithm(IS_RemoveSysError=True, connection_scheme='background_rectangle'):
    """
    比较四谱段典型吸收线采用四种不同拟合方式拟合误差区别
    去除系统误差前/后最大误差比对

    返回:
        fig, axes: 图形和坐标轴对象
    """

    # 创建4个子图，水平排列
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    # 设置图形间距
    plt.subplots_adjust(wspace=0.3, left=0.07, right=0.97, top=0.85, bottom=0.2)

    # 学术严谨配色方案
    COLOR_SCHEME = {
        'gaussian': '#003f5c',  # 深蓝色
        'cubic': '#7a5195',  # 紫色
        'centroid': '#ef5675',  # 粉色
        'super_gaussian': '#ffa600',  # 橙色
        'grid': '#e0e0e0',  # 浅灰色网格
        'background': '#f8f9fa',  # 极浅灰色背景
        'marker_edge': '#ffffff',  # 白色标记边框
        'zero_line': "#51505a",  # 红色 - 零线
        'connection_line': '#cccccc'
    }

    # 标记样式
    MARKER_SCHEME = {
        'gaussian': 'o',  # 圆形 - 高斯拟合
        'cubic': 's',  # 方形 - 三次拟合
        'centroid': '^',  # 上三角 - 质心拟合
        'super_gaussian': 'D'  # 菱形 - 超高斯拟合
    }

    # 标记大小
    MARKER_SIZE = 50

    # 拟合方式名称
    fit_methods = ['Gaussian Fit', 'Cubic Spline', 'Centroid', 'Super-Gaussian Fit']
    fit_methods_short = ['Gauss', 'Cubic', 'Centroid', 'SuperGauss']
    type_offset_id = [2, 7, 8, 9]

    @staticmethod
    def scheme_background_rectangle(ax, x_center, y_min, y_max, width=0.5, alpha=0.5):
        """
        方案1: 背景矩形框连接
        在同一个吸收峰的四个点周围绘制半透明矩形背景
        """
        rect = Rectangle((x_center - width / 2, y_min), width, y_max - y_min,
                         facecolor='#e0e0e0', alpha=alpha, edgecolor='none',
                         zorder=0, linewidth=0)
        ax.add_patch(rect)
        return rect

    @staticmethod
    def scheme_alternating_background(ax, x_centers, y_global_min, y_global_max, alpha=0.8):
        """
        方案6: 交替背景色
        为不同吸收峰使用交替的背景色
        """
        for i, x_center in enumerate(x_centers):
            if i % 2 == 0:  # 偶数索引用浅灰色
                color = '#f1f1f'
            else:  # 奇数索引用更浅的灰色
                color = '#fafafa'

            width = 0.5  # 矩形宽度
            rect = Rectangle((x_center - width / 2, y_global_min),
                             width, y_global_max - y_global_min,
                             facecolor=color, alpha=alpha,
                             edgecolor='none', zorder=-1)
            ax.add_patch(rect)

    # 遍历四个谱段
    for band_idx in range(4):
        ax = axes[band_idx]

        # 获取当前谱段参数
        Frhf_band = get_typical_frhf(band_idx)
        FWHM = Def.FWHM_Cal_List[band_idx]
        ILS_n = Def.ILS_N_Cal[band_idx]
        Nsr = Def.N_Sr_Cal[band_idx]
        band_name = Def.Band_Name[band_idx]
        band_short_name = Def.Band_FullName[band_idx]

        # 设置子图背景色
        ax.set_facecolor(COLOR_SCHEME['background'])

        # 为每个吸收线位置创建基础x坐标
        x_base_positions = np.arange(len(Frhf_band))

        # 为四种拟合方法添加轻微水平偏移，避免重叠
        # jitter_offsets = [-0.15, -0.05, 0.05, 0.15]  # 四种拟合方法的水平偏移
        jitter_offsets = [0, 0, 0, 0]

        # 存储每个拟合方法的最大误差
        max_errors = {method: [] for method in fit_methods_short}

        # 存储所有误差值，用于设置y轴范围
        all_error_values = []

        # 遍历每个夫朗禾费吸收线
        for i, frhf_point in enumerate(Frhf_band):
            x_center = x_base_positions[i]
            peak_x_positions = []
            peak_y_values = []

            # 存储每个吸收峰的数据，用于连接方案
            peak_data = []  # 每个元素是(x_center, [四个点的x坐标], [四个点的y坐标])

            # 遍历四种拟合方式
            for fit_idx, fit_method in enumerate(fit_methods_short):
                # 数据读取
                folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\'. \
                    format(band_name, FWHM, Nsr, ILS_n)
                filename = r'FWHM{}_Frhf{}.csv'.format(FWHM, frhf_point)
                df_frhf_peak = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[0], header=None,
                                              encoding='utf-8')
                df_offset = pds.read_table(folder_name + filename, sep=',', skiprows=1,
                                           usecols=[type_offset_id[fit_idx]],
                                           header=None, encoding='utf-8')
                offset0 = df_offset.values
                if fit_idx in [1, 2]:
                    offset0 = offset0 - df_frhf_peak

                # 去除系统误差：减去平均值
                offset_corrected = offset0 - np.mean(offset0)

                if IS_RemoveSysError:
                    # 计算去除系统误差后最大绝对误差
                    max_error = np.max(np.abs(offset_corrected))
                else:
                    # 计算去除系统误差前平均误差
                    max_error = np.abs(np.mean(offset0))

                if IS_RemoveSysError:
                    # 存储去除系统误差后最大绝对误差
                    max_errors[fit_method].append(max_error)
                else:
                    # 存储去除系统误差前平均误差
                    max_errors[fit_method].append(np.abs(np.mean(offset0)))

                # 计算点的实际x位置
                x_pos = x_center + jitter_offsets[fit_idx]
                peak_x_positions.append(x_pos)
                peak_y_values.append(max_error)

            # 存储这个吸收峰的数据
            peak_data.append({
                'x_center': x_center,
                'x_positions': peak_x_positions,
                'y_values': peak_y_values,
                'y_min': min(peak_y_values),
                'y_max': max(peak_y_values)
            })

            # 应用视觉连接方案
            if connection_scheme == 'background_rectangle':
                # 方案1: 背景矩形框连接
                for peak in peak_data:
                    scheme_background_rectangle(
                        ax, peak['x_center'], peak['y_min'], peak['y_max'])

            elif connection_scheme == 'alternating_background':
                # 方案6: 交替背景色
                x_centers = [peak['x_center'] for peak in peak_data]
                y_global_min = min([peak['y_min'] for peak in peak_data])
                y_global_max = max([peak['y_max'] for peak in peak_data])
                scheme_alternating_background(ax, x_centers, y_global_min, y_global_max)

        # 绘制每种拟合方式的最大误差
        for fit_idx, (fit_method, fit_short) in enumerate(zip(fit_methods, fit_methods_short)):
            # 获取颜色和标记
            if fit_short == 'Gauss':
                color = COLOR_SCHEME['gaussian']
                marker = MARKER_SCHEME['gaussian']
            elif fit_short == 'Cubic':
                color = COLOR_SCHEME['cubic']
                marker = MARKER_SCHEME['cubic']
            elif fit_short == 'Centroid':
                color = COLOR_SCHEME['centroid']
                marker = MARKER_SCHEME['centroid']
            else:  # SuperGauss
                color = COLOR_SCHEME['super_gaussian']
                marker = MARKER_SCHEME['super_gaussian']

            # 获取该拟合方法的最大误差数据
            error_data = max_errors[fit_short]

            # 计算每个点的x位置（添加水平偏移）
            x_positions = x_base_positions + jitter_offsets[fit_idx]

            # 绘制数据点，使用不同的透明度提高可区分性
            alpha_values = 0.85 - 0.1 * fit_idx  # 越靠后的方法透明度越低

            ax.scatter(x_positions, error_data,
                       color=color,
                       marker=marker,
                       s=MARKER_SIZE,
                       edgecolors=COLOR_SCHEME['marker_edge'],
                       linewidths=1.0,
                       alpha=alpha_values,  # 使用不同透明度
                       label=fit_method,
                       zorder=5 - fit_idx)  # 不同的zorder确保绘制顺序

            # 绘制零线，帮助观察接近0的值
            ax.axhline(y=0, color=COLOR_SCHEME['zero_line'],
                       linestyle='--', linewidth=0.7, alpha=0.4, zorder=1)

            # 设置子图标题
            title_text = f'{band_short_name}'
            ax.set_title(title_text,
                         fontsize=12, fontweight='bold', pad=8, loc='center')

            # 设置X轴
            ax.set_xlabel('Selected Fraunhofer Lines (nm)', fontsize=10, fontweight='bold')
            ax.set_xticks(x_base_positions)
            # 使用吸收线波长作为x轴标签
            ax.set_xticklabels([f'{pos:.3f}' for pos in Frhf_band],
                               rotation=25, ha='center', fontsize=9)

            # 设置X轴范围
            ax.set_xlim(-0.5, len(Frhf_band) - 0.5)

            # 设置Y轴
            if IS_RemoveSysError:
                ax.set_ylabel('Max Absolute Residual (nm)', fontsize=10, fontweight='bold')
            else:
                ax.set_ylabel('Mean Absolute Residual (nm)', fontsize=10, fontweight='bold')

            # 设置Y轴范围，确保接近0的值能清晰显示
            if all_error_values:
                max_error = max(all_error_values)
                min_error = min(all_error_values)

                # 如果所有误差值都很小，设置合适的y轴范围
                if max_error < 1e-4:
                    y_max = max_error * 3
                else:
                    y_max = max_error * 1.3

                # 确保y轴下限为负值，以便零线清晰可见
                y_min = -0.05 * y_max
                ax.set_ylim(y_min, y_max)

            # 使用科学计数法格式化y轴
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

            # 设置网格
            ax.grid(True, which='major', linestyle='-',
                    linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'], axis='y')
            ax.grid(True, which='minor', linestyle=':',
                    linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'], axis='y')

            # 添加次要刻度
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))

            # 设置刻度参数
            ax.tick_params(axis='both', which='major', length=4, width=0.8)
            ax.tick_params(axis='both', which='minor', length=2, width=0.5)

            # 为每个子图添加编号
            ax.text(0.02, 0.98, f'({chr(97 + band_idx)})',
                    transform=ax.transAxes,
                    fontsize=11,
                    fontweight='bold',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              alpha=0.9, edgecolor='gray', linewidth=0.5))

            # 只在第一个子图添加图例
            if band_idx == 0:
                ax.legend(loc='upper right', fontsize=10, framealpha=0.9,
                          edgecolor='gray', ncol=1)

        # # 设置图形总标题
        # fig.suptitle('Comparison of Maximum Fitting Errors After Systematic Error Correction\n'
        #              'Four Fitting Methods Across Four Spectral Bands',
        #              fontsize=12, fontweight='bold', y=0.98)

        # 调整布局
        plt.tight_layout(rect=[0, 0, 1, 0.9])

    if IsSaveFlag:
        if IS_RemoveSysError:
            fig.savefig(SaveRootPath + f'四种拟合方式最大拟合误差_去除系统误差后.png', dpi=300, bbox_inches='tight')
        else:
            fig.savefig(SaveRootPath + f'四种拟合方式平均拟合误差_去除系统误差前.png', dpi=300, bbox_inches='tight')

    plt.show()
    return fig, axes


# 超高斯函数随阶次N变化线型变化
def super_gaussian_ilsn_variation(fwhm=0.0657, N_start=2.0, N_end=3.5, N_step=0.5, x_range=(-0.2, 0.2)):
    """
    绘制不同阶次的超高斯函数曲线（固定FWHM，N从2.0到3.5变化），包含细节子图
    
    参数:
        fwhm: 固定的半高全宽值 (默认0.1 nm)
        N_start: 起始阶次 (默认2.0)
        N_end: 结束阶次 (默认3.5)
        N_step: 阶次步长 (默认0.5)
        x_range: x轴范围 (默认(-0.2, 0.2) nm)
    
    返回:
        fig, ax_main: 图形和坐标轴对象
    """

    # 生成阶次列表
    N_values = np.arange(N_start, N_end + 0.1, N_step)
    N_values = [round(N, 1) for N in N_values]  # 避免浮点数精度问题

    print(f"FWHM = {fwhm} nm")
    print(f"N values: {N_values}")

    # 创建图形
    fig, ax_main = plt.subplots(figsize=(9, 6))

    # 生成x轴数据
    x = np.linspace(x_range[0], x_range[1], 1000)

    # 学术严谨配色方案
    COLOR_SCHEME = {
        'N_2_0': '#003f5c',  # 深蓝色 - N=2.0
        'N_2_5': '#7a5195',  # 紫色 - N=2.5
        'N_3_0': '#ef5675',  # 粉色 - N=3.0
        'N_3_5': '#ffa600',  # 橙色 - N=3.5
        'grid': '#e0e0e0',  # 浅灰色网格
        'background': '#f8f9fa',  # 极浅背景
        'fwhm_line': '#666666',  # 灰色 - FWHM线
        'subplot_bg': '#f0f0f0'  # 子图背景色
    }

    # 线型方案
    LINE_STYLES = ['-', '--', '-.', ':']

    # 存储每条曲线的数据，用于子图
    curves_data = []

    # 绘制不同阶次的超高斯函数
    for i, N in enumerate(N_values):
        # 计算宽度参数c
        c = fwhm / (2 * np.sqrt(2) * np.power(np.log(2), 1 / N))
        print(f"N = {N}: c = {c:.6f} nm")

        # 计算超高斯函数
        ils = m_ils.super_gaussian(x, [1.0, 0.0, c, N])

        # 获取颜色
        if N == 2.0:
            color = COLOR_SCHEME['N_2_0']
        elif N == 2.5:
            color = COLOR_SCHEME['N_2_5']
        elif N == 3.0:
            color = COLOR_SCHEME['N_3_0']
        elif N == 3.5:
            color = COLOR_SCHEME['N_3_5']
        else:
            # 使用viridis色彩映射
            cmap = plt.cm.viridis
            color = cmap(i / len(N_values))

        # 获取线型
        linestyle = LINE_STYLES[i % len(LINE_STYLES)]

        # 绘制曲线
        line, = ax_main.plot(x, ils,
                             color=color,
                             linewidth=1.5,
                             linestyle=linestyle,
                             alpha=0.9,
                             label=f'N = {N}',
                             zorder=5 - i)  # 确保N小的在上层

        # 保存曲线数据用于子图
        curves_data.append({
            'N': N,
            'color': color,
            'linestyle': linestyle,
            'x': x,
            'ils': ils,
            'c': c
        })

        # 计算半高宽点
        half_max = 0.5
        idx_half = np.where(ils >= half_max)[0]
        if len(idx_half) > 0:  # 确保找到半高宽点
            x_left_idx, x_right_idx = idx_half[0], idx_half[-1]
            x_left, x_right = x[x_left_idx], x[x_right_idx]

            # 绘制FWHM标记
            if i == 0:  # 只对第一条曲线绘制FWHM标记
                # 在半高点添加标记
                ax_main.plot(x_left, half_max, 'o',
                             color=color, markersize=7,
                             markeredgecolor='white', markeredgewidth=1.0,
                             zorder=10)
                ax_main.plot(x_right, half_max, 'o',
                             color=color, markersize=7,
                             markeredgecolor='white', markeredgewidth=1.0,
                             zorder=10)

                # 添加垂直线
                ax_main.vlines(x=[x_left, x_right], ymin=0, ymax=half_max,
                               colors=COLOR_SCHEME['fwhm_line'], linewidth=0.8,
                               linestyle='--', alpha=0.7, zorder=4)

                # 添加水平线连接
                ax_main.hlines(y=half_max, xmin=x_left, xmax=x_right,
                               colors=COLOR_SCHEME['fwhm_line'], linewidth=0.8,
                               linestyle='-', alpha=0.7, zorder=4)

                # 添加FWHM标注 - 提高zorder确保不被遮挡
                ax_main.text((x_left + x_right) / 2, half_max + 0.02,
                             f'{fwhm:.4f} nm',
                             fontsize=8, ha='center', va='bottom', color=color,
                             bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                       alpha=0.9, edgecolor='gray', linewidth=0.5),
                             zorder=12)  # 提高zorder

    # 设置坐标轴标签
    ax_main.set_xlabel('Relative Wavelength (nm)', fontsize=12, fontweight='bold')
    ax_main.set_ylabel('Normalized Intensity', fontsize=12, fontweight='bold')

    # 设置网格
    ax_main.grid(True, which='major', linestyle='-',
                 linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'], zorder=0)
    ax_main.grid(True, which='minor', linestyle=':',
                 linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'], zorder=0)

    # 设置背景色
    ax_main.set_facecolor(COLOR_SCHEME['background'])

    # 设置X轴范围
    ax_main.set_xlim(x_range[0], x_range[1])

    # 设置Y轴范围
    ax_main.set_ylim(0, 1.1)

    # 设置X轴刻度
    ax_main.xaxis.set_major_locator(MultipleLocator(0.1))
    ax_main.xaxis.set_minor_locator(AutoMinorLocator(5))

    # 设置Y轴刻度
    ax_main.yaxis.set_major_locator(MultipleLocator(0.2))
    ax_main.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 设置刻度参数
    ax_main.tick_params(axis='both', which='major', length=4, width=0.8)
    ax_main.tick_params(axis='both', which='minor', length=2, width=0.5)

    # 添加图例
    ax_main.legend(loc='lower right', fontsize=10, framealpha=0.9, edgecolor='gray',
                   title='Super-Gaussian Order N', title_fontsize=11, ncol=1)

    # 添加半高全宽参考线
    ax_main.axhline(y=0.5, color=COLOR_SCHEME['fwhm_line'], linestyle='--',
                    linewidth=0.8, alpha=0.5, label='Half Maximum', zorder=1)

    # 在左上角添加高斯函数说明
    # gaussian_note = 'Note: N=2 corresponds to Gaussian function\nAll curves have the same FWHM'
    # ax_main.text(0.02, 0.98, gaussian_note,
    #              transform=ax_main.transAxes,
    #              fontsize=8,
    #              verticalalignment='top',
    #              bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
    #              zorder=10)

    # 创建子图
    # 位置：右上方，相对位置
    ax_inset = plt.axes([0.72, 0.65, 0.22, 0.24])  # 左，下，宽，高

    # 设置子图范围
    sub_x_min = -fwhm / 2 - 0.03
    sub_x_max = fwhm / 2 + 0.03
    sub_y_min = 0.5
    sub_y_max = 1.05

    # 在子图中重新绘制曲线
    for curve in curves_data:
        N = curve['N']
        color = curve['color']
        linestyle = curve['linestyle']

        # 生成子图的x数据
        x_sub = np.linspace(sub_x_min, sub_x_max, 500)

        # 重新计算子图范围内的超高斯函数
        ils_sub = m_ils.super_gaussian(x_sub, [1.0, 0.0, curve['c'], N])

        # 在子图中绘制
        ax_inset.plot(x_sub, ils_sub,
                      color=color,
                      linewidth=1.5,
                      linestyle=linestyle,
                      alpha=0.9,
                      label=f'N = {N}',
                      zorder=5 - N_values.index(N))

    # 设置子图范围
    ax_inset.set_xlim(sub_x_min, sub_x_max)
    ax_inset.set_ylim(sub_y_min, sub_y_max)

    # 设置子图网格
    ax_inset.grid(True, which='major', linestyle='-',
                  linewidth=0.4, alpha=0.4, color=COLOR_SCHEME['grid'], zorder=0)
    ax_inset.grid(True, which='minor', linestyle=':',
                  linewidth=0.2, alpha=0.2, color=COLOR_SCHEME['grid'], zorder=0)

    # 设置子图背景色
    ax_inset.set_facecolor(COLOR_SCHEME['subplot_bg'])

    # 设置子图刻度
    ax_inset.xaxis.set_major_locator(MultipleLocator(0.05))
    ax_inset.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax_inset.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_inset.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 设置子图刻度参数
    ax_inset.tick_params(axis='both', which='major', labelsize=8, length=3, width=0.6)
    ax_inset.tick_params(axis='both', which='minor', length=1.5, width=0.4)

    # 添加子图边框
    for spine in ax_inset.spines.values():
        spine.set_edgecolor('gray')
        spine.set_linewidth(1.0)

    # 在子图中添加FWHM参考线
    ax_inset.axhline(y=0.5, color=COLOR_SCHEME['fwhm_line'], linestyle='--',
                     linewidth=0.8, alpha=0.5, zorder=1)

    # 添加子图标题
    ax_inset.text(0.5, 1.05, f'x: [{sub_x_min:.3f}, {sub_x_max:.3f}]',
                  transform=ax_inset.transAxes, fontsize=10,
                  ha='center', va='bottom', style='italic')

    # 在主图中添加矩形框，指示子图范围
    rect = plt.Rectangle(
        (sub_x_min, sub_y_min),  # 左下角坐标
        sub_x_max - sub_x_min,  # 宽度
        sub_y_max - sub_y_min,  # 高度
        linewidth=1.2,
        linestyle='-',
        edgecolor='gray',
        facecolor='none',
        alpha=0.6,
        zorder=5  # 降低zorder避免遮挡FWHM标注
    )
    ax_main.add_patch(rect)

    # 添加连接线
    con = ConnectionPatch(
        xyA=(sub_x_max, sub_y_min),  # 矩形右上角
        xyB=(0.5, -0.1),  # 子图的左下角在figure坐标系中的位置
        coordsA="data",
        coordsB="axes fraction",  # 使用子图的坐标
        axesA=ax_main,
        axesB=ax_inset,
        color="grey",
        alpha=0.5,
        linewidth=1.0,
        linestyle="-"
    )
    fig.add_artist(con)

    # 调整布局
    plt.tight_layout()

    if IsSaveFlag:
        fig.savefig(SaveRootPath + f'超高斯函数_N变化.png', dpi=300, bbox_inches='tight')
    plt.show()

    return fig, ax_main


# 某谱段典型吸收线拟合误差随系统参数变化 (FWHM,Nsr,ILS_n)
def offset_param_change(band_idx=2, _type='FWHM'):
    """
    绘制拟合误差随仪器参数变化的曲线
    
    参数:
    band_idx: 波段索引，默认为2
    _type: 变化参数类型（FWHM,Nsr,ILSn）
    返回:
    fig: matplotlib图形对象
    """
    # 设置科技论文绘图风格
    # plt.style.use('seaborn-v0_8-whitegrid')
    # plt.style.use(['science', 'nature', 'no-latex']) 

    # 获取当前谱段参数
    Frhf_band = get_typical_frhf(band_idx)
    FWHM = Def.FWHM_List[band_idx]
    FWHM_Cal = Def.FWHM_Cal_List[band_idx]
    FWHM_test = np.append(np.arange(FWHM - 0.020, FWHM + 0.020 + 0.004, 0.004), FWHM_Cal)
    ILS_n = Def.ILS_N_Cal[band_idx]
    ILSn_test = np.append(np.arange(2, 4 + 0.2, 0.2), ILS_n)
    Nsr = Def.N_Sr_Cal[band_idx]
    Nsr_test = np.append(np.arange(2, 4 + 0.2, 0.2), Nsr)
    band_name = Def.Band_Name[band_idx]

    if _type == 'FWHM':
        param_test = FWHM_test
        param_cal = FWHM_Cal
    elif _type == 'ILS_n':
        param_test = ILSn_test
        param_cal = ILS_n
    else:
        param_test = Nsr_test
        param_cal = Nsr

    # 创建图形，设置合适的大小和DPI
    fig, ax = plt.subplots(figsize=(8, 6))

    # 深色系配色方案  
    colors = ['#1B4F72', '#0E6251', '#7D6608', '#6E2C00',
              '#4A235A', '#1B2631', '#7E5109', '#2E4053', "#CB191F"]
    # 浅色系配色方案 
    # colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', 
    #       '#9467bd', '#8c564b', '#e377c2', "#210be2", "#3886e7"]

    markers = ['o', 's', '^', 'D', 'v', 'p', '>']
    line_styles = ['-', '--', '-.', ':']

    # 为每个frhf值绘制曲线
    offset_max = 0.0
    for i, frhf in enumerate(Frhf_band):
        offset_aver = []
        offset_aver_ty = 0.0
        for pindx, param_id in enumerate(param_test):
            # 构建数据文件路径
            if _type == 'FWHM':
                param_id = round(param_id, 4)
                folder_name = f'./Data_OUT/{band_name}/FWHM{param_id}_Nsr{Nsr:.1f}_SuperGussian{ILS_n}/'
                filename = f'FWHM{param_id}_Frhf{frhf}.csv'
            elif _type == 'ILS_n':
                param_id = round(param_id, 2)
                folder_name = f'./Data_OUT/{band_name}/FWHM{FWHM_Cal}_Nsr{Nsr:.1f}_SuperGussian{param_id}/'
                filename = f'FWHM{FWHM_Cal}_Frhf{frhf}.csv'
            else:
                folder_name = f'./Data_OUT/{band_name}/FWHM{FWHM_Cal}_Nsr{param_id:.1f}_SuperGussian{ILS_n}/'
                filename = f'FWHM{FWHM_Cal}_Frhf{frhf}.csv'

            try:
                # 读取数据
                df = pds.read_table(folder_name + filename, sep=',',
                                    skiprows=1, usecols=[2],
                                    header=None, encoding='utf-8')
                offset = df.values.reshape(-1)

                if np.average(np.abs(offset)) > offset_max:
                    offset_max = np.average(np.abs(offset))
                if pindx == len(param_test) - 1:
                    # 标定FWHM下的拟合误差
                    offset_aver_ty = np.average(np.abs(offset))
                else:
                    # 计算拟合误差绝对值均值
                    offset_aver.append(np.average(np.abs(offset)))
            except FileNotFoundError:
                print(f"文件未找到: {folder_name + filename}")

        # 准备x轴数据（排除标定点）
        x = param_test[:-1] if len(param_test) > 1 else param_test

        # 选择颜色
        color_idx = i % len(colors)

        # 绘制主曲线 - 统一使用虚线
        ax.plot(x, offset_aver,
                color=colors[color_idx],
                marker=markers[color_idx],  # 使用圆形标记
                linestyle='-',  # 统一使用虚线
                linewidth=1.5,
                markersize=8,
                markeredgecolor='k',
                markeredgewidth=0.8,
                markerfacecolor=colors[color_idx],
                label=f'FL @ {frhf} nm',
                alpha=0.6)

        # 标记标定点
        # ax.plot(FWHM_Cal, offset_aver_ty, 
        #         color=colors[color_idx],
        #         marker='o',  # 使用圆形标记
        #         markersize=10,
        #         markeredgecolor='black',
        #         markeredgewidth=0.5,
        #         markerfacecolor=colors[color_idx],
        #         zorder=5)  # 确保标定点在最上面

    # FWHM竖线 
    # ax.axvline(x=FWHM, color=colors[-1], linestyle='--', linewidth=1.5, alpha=0.7, 
    #            label=f'Nominal FWHM: {FWHM:.4f}')

    # FWHM_Cal竖线
    ax.axvline(x=param_cal, color='k', linestyle='-.', linewidth=1)  # label=f'Calibrated FWHM: {FWHM_Cal:.4f}'
    if _type == 'FWHM':
        yloc = [-1e-3, -2e-3, -1e-3, -1e-3]
        ax.text(param_cal + (abs(param_test[0] - param_test[1]) / 1), offset_max + yloc[band_idx],
                '$\mathrm{FWHM_{cal}}$' + f': {param_cal} nm', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))
    elif _type == 'ILS_n':
        yloc = [1e-3, -2e-3, -4e-3, -4e-3]
        ax.text(param_cal - (abs(param_test[0] - param_test[1]) / 3), offset_max + yloc[band_idx],
                r'$N_{\mathrm{cal}}$' + f': {param_cal}', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))
    else:
        yloc = [1e-3, -1e-3, -5e-3, -3e-3]
        ax.text(param_cal - (abs(param_test[0] - param_test[1]) / 3), offset_max + yloc[band_idx],
                r'$N_{\mathrm{sr,cal}}$' + f': {param_cal}', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))

    # FWHM/10横线
    ax.axhline(y=FWHM / 10.0, color='k', linestyle='-.', linewidth=1)  # label=f'FWHM/10: {FWHM/10.0:.4f}'
    if _type == 'FWHM':
        xloc = [2e-4, 4e-4, -7e-4, 4e-4]
        ax.text(x[-1], FWHM / 10 + xloc[band_idx], '$\mathrm{FWHM}/10$' + f': {FWHM / 10.0:.3f} nm', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))
    elif _type == 'ILS_n':
        xloc = [-2.5e-4, -6e-4, -6e-4, 4e-4]
        ax.text(x[0], FWHM / 10 + xloc[band_idx], '$\mathrm{FWHM}/10$' + f': {FWHM / 10.0:.3f} nm', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))
    else:
        xloc = [-2.5e-4, 3e-4, 4e-4, -6e-4]
        ax.text(x[0], FWHM / 10 + xloc[band_idx], '$\mathrm{FWHM}/10$' + f': {FWHM / 10.0:.3f} nm', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))

    # ax.set_facecolor('#F8F9F9')

    # 设置坐标轴
    ax.set_ylim(-0.001, offset_max + 3e-3)
    if _type == 'FWHM':
        ax.invert_xaxis()  # 反转x轴

    # 设置坐标轴标签
    if _type == 'FWHM':
        ax.set_xlabel('$\mathrm{FWHM}$ (nm)', fontsize=12, fontweight='bold')
    elif _type == 'ILS_n':
        ax.set_xlabel('Super-Gaussian Order, $N$', fontsize=12, fontweight='bold')
    else:
        ax.set_xlabel(r'$N_{\mathrm{sr}}$', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fitting Residual (nm)', fontsize=12, fontweight='bold')

    # 设置刻度
    ax.tick_params(axis='both', which='major', direction='in', length=6, width=1.5, labelsize=10)
    ax.tick_params(axis='both', which='minor', direction='in', length=3, width=1)

    # 添加网格（更精细）
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.7)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.5)
    ax.minorticks_on()

    # 添加图例
    ax.legend(loc='upper right', frameon=True, framealpha=0.9,
              edgecolor='black', fancybox=False, fontsize=10, ncol=2)

    # 添加标题
    # ax.set_title(f'Fitting Error vs. Spectral Resolution (Band: {band_name})', 
    #              fontsize=12, fontweight='bold', pad=12)

    # 调整布局某谱段典型吸收线拟合误差随系统参数变化
    plt.tight_layout()
    if IsSaveFlag:
        fig.savefig(SaveRootPath + f'{Def.Fig_BandName[band_idx]}_拟合误差随{_type}变化.png', dpi=300,
                    bbox_inches='tight')

    # 显示图形
    plt.show()

    return fig


# 不同随机误差条件下拟合误差统计
def offset_random(band_idx, _type, IsCorrected=True):
    """
    不同随机误差条件下拟合误差统计
    
    参数:
    ----------
    band_idx : int
        波段索引
    _type : str
        参数类型，'SNR' 或 'Uncertainty'
    """

    # 模拟获取数据
    Frhf_band = get_typical_frhf(band_idx)
    FWHM = Def.FWHM_List[band_idx]
    FWHM_Cal = Def.FWHM_Cal_List[band_idx]
    ILS_n = Def.ILS_N_Cal[band_idx]
    Nsr = Def.N_Sr_Cal[band_idx]
    band_name = Def.Band_Name[band_idx]

    SNR = Def.SNR_List[band_idx]
    SNR_Cal = Def.SNR_List_Cal[band_idx]
    Uncertainty = Def.Uncertainty
    Uncertainty_Cal = Def.Uncertainty_Cal[band_idx]

    SNR_test = np.append(np.arange(SNR - 100, SNR + 100 + 20, 20), SNR_Cal)  # 分析当前信噪比 ±100
    Uncertainty_test = np.append(np.arange(Uncertainty - 0.0005, Uncertainty + 0.0025 + 0.0005, 0.0005),
                                 Uncertainty_Cal)

    if _type == 'SNR':
        param_test = SNR_test
        param_label = 'SNR'
    else:
        param_test = Uncertainty_test
        param_label = 'Uncertainty'

    for (j, frhf) in zip(range(min(7, len(Frhf_band))), Frhf_band):
        # 读取系统误差数据
        folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\' \
            .format(band_name, FWHM_Cal, Nsr, ILS_n)
        filename = r'FWHM{}_Frhf{}.csv'.format(FWHM_Cal, frhf)
        df = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                            header=None, encoding='utf-8')
        offset0 = df.values
        offset0 = offset0.reshape(-1)
        offset_aver = np.average(offset0)  # 计算系统误差

        # 为每个参数值创建图形
        for (i_s, param_i) in zip(range(min(5, len(param_test))), param_test):
            # 创建图形
            fig = plt.figure(figsize=(8, 5))

            # 创建极坐标子图
            ax = plt.subplot(1, 1, 1, projection='polar')

            # 读取噪声数据
            if _type == 'SNR':
                folder_name = f'./Data_OUT/{band_name}_Random/FWHM{FWHM_Cal}_Nsr{Nsr}_SuperGussian{ILS_n}_SNRref{param_i}_Un{Uncertainty_Cal}/'
            else:
                folder_name = f'./Data_OUT/{band_name}_Random/FWHM{FWHM_Cal}_Nsr{Nsr}_SuperGussian{ILS_n}_SNRref{SNR_Cal}_Un{param_i}/'

            filename = f'FWHM{FWHM_Cal}_Frhf{frhf}.csv'

            df = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                header=None, encoding='utf-8')

            offset0 = df.values
            offset0 = offset0.reshape(-1)
            if IsCorrected:
                offset = offset0 - offset_aver  # 去除系统误差影响
            else:
                offset = offset0  # 不去除系统误差影响

            # 计算统计信息
            offset_abs = np.abs(offset)
            mean_offset = np.mean(offset_abs)
            std_offset = np.std(offset_abs)
            max_offset = np.max(offset_abs)
            max99_offset = np.percentile(np.abs(offset_abs), 99)

            # 统计拟合误差小于1/10, 1/20光谱分辨率次数
            num10 = np.sum(offset < FWHM / 10)
            p10 = num10 / len(offset)
            num20 = np.sum(offset < FWHM / 20)
            p20 = num20 / len(offset)

            # 生成角度（均匀分布）
            angles = np.linspace(0, 2 * np.pi, len(offset), endpoint=False)

            # 绘制散点 - 使用颜色映射表示数值大小
            scatter = ax.scatter(angles, offset_abs,
                                 c=offset_abs,  # 使用数值作为颜色映射
                                 cmap='viridis',
                                 s=30,  # 点的大小
                                 alpha=0.6,  # 透明度
                                 edgecolors='black',  # 边缘颜色
                                 linewidth=0.5,  # 边缘线宽
                                 zorder=5,  # 图层顺序
                                 vmin=0, vmax=max_offset,
                                 label='offset (nm)')  # 颜色映射范围

            theta_ref = np.linspace(0, 2 * np.pi, 200)

            # 添加FWHM/10.0范围填充
            theta_ref_closed = np.append(theta_ref, theta_ref[0])  # 添加第一个点使数组闭合      
            # 创建对应的半径数组
            lower = np.zeros_like(theta_ref_closed)
            upper = np.ones_like(theta_ref_closed) * FWHM / 10.0
            ax.fill(theta_ref_closed, upper,
                    color='wheat', alpha=0.3,
                    label=f'FWHM/10: {FWHM / 10.0:.4f}', zorder=2)

            # 添加FWHM/20.0范围填充
            theta_ref_closed = np.append(theta_ref, theta_ref[0])  # 添加第一个点使数组闭合      
            # 创建对应的半径数组
            lower = np.zeros_like(theta_ref_closed)
            upper = np.ones_like(theta_ref_closed) * FWHM / 20.0
            ax.fill(theta_ref_closed, upper,
                    color='wheat', alpha=0.5,
                    label=f'FWHM/20: {FWHM / 20.0:.4f}', zorder=2)

            # 添加平均值圆
            ax.plot(theta_ref, np.ones_like(theta_ref) * mean_offset,
                    'r--',  # 红色虚线
                    linewidth=2,  # 线宽
                    alpha=0.6,  # 透明度
                    label=f'Mean: {mean_offset:.4f}',  # 图例标签
                    zorder=6)  # 图层顺序

            # 添加标准差范围填充
            # ax.fill_between(theta_ref, 
            #                np.maximum(0, mean_offset - std_offset),  # 下限
            #                mean_offset + std_offset,  # 上限
            #                color='orange',  # 填充颜色
            #                alpha=0.2,  # 透明度
            #                label=f'±1σ: {std_offset:.4f}',  # 图例标签
            #                zorder=2)  # 图层顺序

            # 设置极坐标样式
            if param_label == 'Uncertainty':
                ax.set_title(r'$\mathbf{\delta_{rel}}$' + f' = {param_i * 100:.2f}%  |  FL @ {frhf} nm',
                             fontsize=13, fontweight='bold', pad=20, x=0.27, ha='left')
            else:
                ax.set_title(r'$\mathbf{SNR_{ref}}$' + f' = {param_i}  |  FL @ {frhf} nm',
                             fontsize=13, fontweight='bold', pad=20, x=0.27, ha='left')
            # ax.set_xlabel('Experiment Index (Angle)', fontsize=12, labelpad=10)
            # ax.set_ylabel('|Offset| (Radius)', fontsize=12, labelpad=20)

            # 设置半径标签位置和格式
            ax.set_rlabel_position(45)  # 半径标签位置（角度）

            # 设置半径范围
            r_max = max(0.015, max_offset * 1.05)  # 留20%的边距
            ax.set_rlim(0, r_max)

            # 设置半径刻度
            r_ticks = np.linspace(0, r_max, 6)
            ax.set_rticks(r_ticks[1:])  # 从第二个开始，避免0处标签
            ytick = ax.set_yticklabels([f'{tick:.3f}' for tick in r_ticks[1:]], fontsize=12, zorder=20)

            # 设置角度刻度
            ax.set_xticks(np.linspace(0, 2 * np.pi, 0, endpoint=False))
            # ax.set_xticklabels([''], fontsize=9)

            # 设置网格样式
            ax.grid(True, which='major', linestyle='--', linewidth=1.2, alpha=0.5)
            # 通过spines设置最外层圆形边框
            ax.spines['polar'].set_edgecolor('k')
            ax.spines['polar'].set_linewidth(1.8)
            ax.spines['polar'].set_linestyle('-')
            ax.spines['polar'].set_alpha(0.8)

            # 添加颜色条
            # cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
            # cbar.set_label('|Offset| Magnitude', rotation=270, labelpad=20, fontsize=10)
            # cbar.ax.tick_params(labelsize=9)

            # 创建自定义图例句柄
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='k', alpha=0.6,
                       markersize=6, label='Fitting Residual (nm)', markeredgecolor='black', markeredgewidth=0.5),
                Line2D([0], [0], color='r', linestyle='--', linewidth=2, alpha=0.6, label='Mean'),
                Patch(facecolor='wheat', alpha=0.3, label='$< \mathrm{FWHM}/10$'),
                Patch(facecolor='wheat', alpha=0.8, label='$< \mathrm{FWHM}/20$')
            ]

            # 添加图例
            legend = ax.legend(handles=legend_elements,
                               loc='lower right', bbox_to_anchor=(1.3, 0.0),
                               fontsize=12, framealpha=0.9, edgecolor='k', facecolor='white')
            legend.get_frame().set_linewidth(0.8)
            legend.set_zorder(15)  # 确保图例在顶层

            # 添加统计信息文本框 r'$N_{\mathrm{sr}}$'
            stats_text = (
                    r'$\mathrm{max}$ = ' + f'{max_offset:.4f}nm\n'
            # f'Min = {np.min(offset_abs):.4f}\n'
            # f'Mean = {mean_offset:.4f}nm\n'
                                           r'$\mathrm{mean}$ = ' + f'{mean_offset:.4f}nm\n'
                    # f' Std = {std_offset:.4f}nm\n'
                                                                   r'$P_{\mathrm{FWHM}/10}$ = ' + f'{p10 * 100:<6.2f}%\n'
                                                                                                  r'$P_{\mathrm{FWHM}/20}$ = ' + f'{p20 * 100:<6.2f}%'
            )
            ax.text(0.42, 0.85, stats_text, transform=ax.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8,
                              edgecolor='black', linewidth=0.8),
                    fontsize=10, family='Times New Roman', zorder=10)  # monospace

            # 添加实验条件信息
            # cond_text = (f'Experimental Conditions:\n'
            #             f'Band: {band_name}\n'
            #             f'FWHM: {FWHM_Cal}\n'
            #             f'N_sr: {Nsr}\n'
            #             f'ILS_N: {ILS_n}')
            # ax.text(0.02, 0.02, cond_text, transform=ax.transAxes,
            #        verticalalignment='bottom', horizontalalignment='left',
            #        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, 
            #                 edgecolor='black', linewidth=0.8),
            #        fontsize=9, family='monospace')

            # 调整布局
            plt.tight_layout()

            # 保存图形
            if IsSaveFlag:
                if IsCorrected:
                    savepath = SaveRootPath + f'拟合误差随{_type}变化_去除系统误差后\\{Def.Fig_BandName[band_idx]}\\'
                else:
                    savepath = SaveRootPath + f'拟合误差随{_type}变化_去除系统误差前\\{Def.Fig_BandName[band_idx]}\\'

                if not os.path.exists(savepath):
                    os.makedirs(savepath)
                fig.savefig(savepath + f'{frhf}nm_{param_i}.png', dpi=300, bbox_inches='tight')
                print('Save Figure: ' + savepath + f'{frhf}nm_{param_i}.png')

            # 显示图形
            # plt.show()
            plt.close()


# 对四谱段全部吸收线按照随机误差进行分类
# 0：随机误差＞FWHM/10
# 1：剔除系统误差后随机误差＜FWHM/10
# 2：剔除系统误差后误差＜FWHM/10
def random_error(SaveFlag=None):
    Frhf_Band = []
    for band in range(4):
        band_name = Def.Band_Name
        Frhf = get_frhf(f'./solar/Kurucz/{band_name[band]}_frhf_position.csv', 2)
        N_sr_u = Def.N_Sr_Cal[band]
        ilsN_u = Def.ILS_N_Cal[band]
        FWHM_u = Def.FWHM_Cal_List[band]
        snr_s = Def.SNR_List_Cal[band]
        uncertainty_u = Def.Uncertainty_Cal[band]

        m_Error = []
        m_Error_outAver = []
        RmType = []
        Frhf_s0 = []
        Frhf_s1 = []
        Frhf_s2 = []
        for (j, frhf) in zip(range(len(Frhf)), Frhf):
            folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\' \
                .format(band_name[band], FWHM_u, N_sr_u, ilsN_u)
            filename = r'FWHM{0}_Frhf{1}.csv'.format(FWHM_u, frhf)
            df = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                header=None, encoding='utf-8')
            offset0 = df.values.reshape(-1)
            offset_aver = np.average(offset0)  # 计算系统误差

            folder_name = r'.\Data_OUT\{}\FWHM{}_Nsr{:.1f}_SuperGussian{}_SNRref{}_Un{}\\' \
                .format(band_name[band] + '_Random', FWHM_u, N_sr_u, ilsN_u, snr_s, uncertainty_u)
            filename = r'FWHM{0}_Frhf{1}.csv'.format(FWHM_u, frhf)
            df = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                header=None, encoding='utf-8')
            offset0 = df.values.reshape(-1)
            offset = offset0 - offset_aver  # 去除系统误差影响

            # m_Error_i.append(np.max(np.abs(offset)))
            m_Error.append(np.percentile(np.abs(offset0), 99))  # 计算offset的第99百分位数(剔除异常值影响)
            m_Error_outAver.append(np.percentile(offset, 99))  # 去除系统误差后

            if np.percentile(np.abs(offset0), 99) <= FWHM_u / 10:
                RmType.append(2)
                Frhf_s2.append(frhf)  # 2: 误差＜FWHM/10
            elif np.percentile(np.abs(offset), 99) <= FWHM_u / 10:
                RmType.append(1)
                Frhf_s1.append(frhf)  # 1: 剔除系统误差后误差＜FWHM/10
            else:
                RmType.append(0)
                Frhf_s0.append(frhf)  # 0: 剔除系统误差后误差＞FWHM/10

        Frhf_Band.append([Frhf_s0, Frhf_s1, Frhf_s2])

        if SaveFlag is not None:
            df = pds.DataFrame({'Frhfs': Frhf, 'RmType': RmType, 'Error': m_Error, 'Error_OutAver': m_Error_outAver, })
            df.to_csv(f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_RmError.csv', index=False)
            print(">> Outfile: ", f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_RmError.csv')

            df = pds.DataFrame([
                {'RmType': 0, 'Frhfs': Frhf_s0},
                {'RmType': 1, 'Frhfs': Frhf_s1},
                {'RmType': 2, 'Frhfs': Frhf_s2}
            ])
            df.to_csv(f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_RmType.csv', index=False)
            print(">> Outfile: ", f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_RmType.csv')

    return Frhf_Band


# 对四谱段全部吸收线按照系统误差进行分类
# 0：系统误差＞FWHM/10
# 1：FWHM/10＞系统误差＞FWHM/20
# 2：系统误差＜FWHM/20
def sys_error(SaveFlag=None):
    Frhf_Band = []
    for band in range(4):
        band_name = Def.Band_Name
        Frhf = get_frhf(f'./solar/Kurucz/{band_name[band]}_frhf_position.csv', 2)
        N_sr_u = Def.N_Sr_Cal[band]
        ilsN_u = Def.ILS_N_Cal[band]
        FWHM_u = Def.FWHM_Cal_List[band]

        folder_name = r'.\Data_OUT\{}_sg\FWHM{}_Nsr{:.1f}_SuperGussian{}\\' \
            .format(band_name[band], FWHM_u, N_sr_u, ilsN_u)

        m_Error = []
        SysType = []
        for (j, frhf) in zip(range(len(Frhf)), Frhf):
            filename = r'FWHM{0}_Frhf{1}.csv'.format(FWHM_u, frhf)
            df = pds.read_table(folder_name + filename, sep=',', skiprows=1, usecols=[2],
                                header=None, encoding='utf-8')
            offset0 = df.values.reshape(-1)
            offset_aver = np.abs(np.average(offset0))  # 计算系统误差
            m_Error.append(offset_aver)

        Frhf_0 = []  # 系统误差＞FWHM/10
        Frhf_1 = []  # FWHM/10＞系统误差＞FWHM/20
        Frhf_2 = []  # 系统误差＜FWHM/20

        for (j, frhf) in zip(range(len(Frhf)), Frhf):
            if m_Error[j] >= FWHM_u / 10:
                SysType.append(0)
                Frhf_0.append(frhf)
            elif m_Error[j] <= FWHM_u / 20:
                SysType.append(2)
                Frhf_2.append(frhf)
            else:
                SysType.append(1)
                Frhf_1.append(frhf)
        Frhf_Band.append([Frhf_0, Frhf_1, Frhf_2])

        if SaveFlag is not None:
            df = pds.DataFrame({'Frhfs': Frhf, 'SysType': SysType, 'Error': m_Error})
            df.to_csv(f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_SysError.csv', index=False)
            print(">> Outfile: ", f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_SysError.csv')

            df = pds.DataFrame([
                {'SysType': 0, 'Frhfs': Frhf_0},
                {'SysType': 1, 'Frhfs': Frhf_1},
                {'SysType': 2, 'Frhfs': Frhf_2}
            ])
            df.to_csv(f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_SysType.csv', index=False)
            print(">> Outfile: ", f'./Data_OUT/Fraunhofer/{band_name[band]}_frhf_position_SysType.csv')
    return Frhf_Band


def plot_solar_frhf(wl_frhf, irrad_frhf, frhf_x, frhf_y):
    """
    绘制太阳光谱及 Fraunhofer 吸收线特征图

    参数:
    ----------
    wl_frhf : array_like
        波长数据 (nm)
    irrad_frhf : array_like
        太阳辐照度/辐射亮度数据
    frhf_x : float
        识别到的 Fraunhofer 线中心波长
    frhf_y : float
        识别到的 Fraunhofer 线中心对应的强度
    IsSaveFlag : bool, 可选
        是否保存图片，默认为 False
    SaveRootPath : str, 可选
        图片保存路径，默认为当前目录 './'

    返回:
    ----------
    fig, ax : matplotlib 图形和坐标轴对象
    """
    # 创建图形和坐标轴 (保持 7x6 的统一尺寸)
    fig, ax = plt.subplots(figsize=(7, 6))

    # 绘制太阳光谱曲线 (调整 zorder 置于底层，alpha 增加质感)
    ax.plot(wl_frhf, irrad_frhf, color='black', linewidth=1.5,
            label='Solar spectrum', zorder=2, alpha=0.9)

    # 标记吸收峰中心 (复用参考代码的高对比度视觉风格)
    ax.plot(frhf_x, frhf_y, marker='^', color='#d62728',
            markersize=10, markeredgewidth=2, linestyle='None', markerfacecolor='white', alpha=0.8,
            zorder=4)

    # 新增：绘制吸收线位置的垂直参考线，与高斯拟合图的风格呼应
    ax.axvline(x=frhf_x, color='#9467bd', linestyle='--',
               linewidth=1.5, alpha=0.8, label='FRHF peak', zorder=1)

    # 设置坐标轴标签 (统一加粗及字号)
    ax.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Solar Irradiance (photons·s$^{-1}$·m$^{-2}$·μm$^{-1}$)', fontsize=12, fontweight='bold')

    # 设置主次刻度 (完全复用参考代码参数)
    ax.tick_params(axis='both', which='major', length=6, width=1.2, labelsize=11)
    ax.tick_params(axis='both', which='minor', length=3, width=0.8)

    # 添加次要刻度定位器
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 添加双层网格线 (主网格实线，次网格虚线)
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.2)

    # 添加信息文本框 (展示吸收线中心波长)
    info_text = f'FRHF peak: {frhf_x:.4f} nm'

    # 文本框样式定义 (边缘颜色使用柔和的蓝色系呼应科技感)
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor='#1f77b4', linewidth=1.5, alpha=0.9)

    ax.text(0.05, 0.1, info_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='left',
            bbox=bbox_props, color='black', fontfamily='Times New Roman')

    # 添加图例
    legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
                       edgecolor='black', fancybox=False, frameon=True)
    legend.get_frame().set_linewidth(1.2)

    # 启用数学文本格式 (使坐标轴科学计数法等更美观)
    ax.ticklabel_format(useMathText=True)

    # 调整布局
    # x_pad = (wl_frhf[-1] - wl_frhf[0]) * 0.05
    # ax.set_xlim(wl_frhf[0] - x_pad, wl_frhf[-1] + x_pad)
    # print(wl_frhf[-1]-wl_frhf[0])
    # plt.tight_layout()
    # ax.margins(x=0.05)
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.92)

    # 统一图片保存逻辑 (使用 600 DPI 以满足极高分辨率打印需求)
    if IsSaveFlag:
        filename = f'Fraunhofer_{frhf_x:.4f}.png'
        fig.savefig(SaveRootPath + filename, dpi=300)
        print('SaveFig: ', SaveRootPath + filename)
        plt.close()

    return fig, ax


# 绘制高斯拟合图
def plot_gaussian_fit(wavelength, signal, fit_params, frhf_position, fit_type='gaussian'):
    """
    绘制高斯拟合图
    
    参数:
    ----------
    wavelength : array_like
        波长数据
    signal : array_like
        信号强度数据
    fit_params : array_like
        拟合参数 [amplitude, center, sigma, offset(可选)]
    frhf_position : float
        参考波长位置
    fwhm_cal : float
        计算得到的半高全宽
    fit_type : str
        拟合类型: 'gaussian' 或 'super_gaussian'
    """

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(7, 6))

    # 绘制原始数据点
    ax.plot(wavelength, signal, 'o', color='#1f77b4', markersize=8,
            markerfacecolor='white', markeredgewidth=1.5,
            label='Measured signal', zorder=3, alpha=0.8)

    # 生成拟合曲线
    x_fit = np.linspace(np.min(wavelength), np.max(wavelength), 1000)

    if fit_type == 'gaussian':
        y_fit = m_ils.gaussian(x_fit, fit_params)
        fit_label = 'Gaussian fit'
        line_color = '#d62728'
    elif fit_type == 'super_gaussian':
        y_fit = m_ils.super_gaussian(x_fit, fit_params)
        fit_label = 'Super-Gaussian fit'
        line_color = '#2ca02c'
    else:
        raise ValueError("fit_type must be 'gaussian' or 'super_gaussian'")

    # 绘制拟合曲线
    ax.plot(x_fit, y_fit, color='k', linewidth=2,
            label=fit_label, zorder=2)

    # 标记拟合峰值
    center = fit_params[1]
    amplitude = fit_params[0]
    fwhm_cal = fit_params[2]
    ax.plot(center, amplitude, 'x', color='#d62728', markersize=10,
            markerfacecolor='white', markeredgewidth=2,
            label='Fitted peak', zorder=4)

    # 绘制参考线
    # FRHF参考线
    ax.axvline(x=frhf_position, color='#9467bd', linestyle='--',
               linewidth=1.5, alpha=0.8, label='FRHF reference', zorder=1)

    # 计算偏移量
    offset = center - frhf_position
    offset_relative = abs(offset) / fwhm_cal

    # 设置坐标轴标签
    ax.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized intensity', fontsize=12, fontweight='bold')

    # 设置刻度
    ax.tick_params(axis='both', which='major', length=6, width=1.2, labelsize=11)
    ax.tick_params(axis='both', which='minor', length=3, width=0.8)

    # 添加次要刻度
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.2)

    # 添加信息文本框
    # 根据偏移量确定文本颜色
    if offset_relative < 0.1:
        text_color = '#2ca02c'  # 绿色，偏移小
        offset_status = 'Excellent'
    elif offset_relative < 0.2:
        text_color = '#ff7f0e'  # 橙色，偏移中等
        offset_status = 'Acceptable'
    else:
        text_color = '#d62728'  # 红色，偏移大
        offset_status = 'Large'

    # 创建信息文本
    info_text = (
        f'FRHF reference: {frhf_position:.4f} nm\n'
        f'Fitted peak: {center:.4f} nm\n'
        f'Absolute residual: {abs(offset):.4f} nm'
        # f'Relative offset: {offset_relative:.3f} × FWHM\n'
        # f'Status: {offset_status}'
    )

    # 添加文本框
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor='#2ca02c', linewidth=1.5, alpha=0.9)

    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='left',
            bbox=bbox_props, color='black', fontfamily='Times New Roman')  # monospace

    # 添加图例
    legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
                       edgecolor='black', fancybox=False, frameon=True)
    legend.get_frame().set_linewidth(1.2)

    # 启用数学文本格式
    ax.ticklabel_format(useMathText=True)

    # 设置标题
    # ax.set_title('Gaussian Fit of Spectral Line', fontsize=13, fontweight='bold', pad=12)

    # 调整布局
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.92)

    if IsSaveFlag:
        if fit_type == 'gaussian':
            fig.savefig(SaveRootPath + f'Gaussian_fit_{frhf_position:.4f}.png', dpi=300)
            print('SaveFig: ', SaveRootPath + f'Gaussian_fit_{frhf_position:.4f}.png')
            plt.close()
        elif fit_type == 'super_gaussian':
            fig.savefig(SaveRootPath + f'SuperGaussian_fit_{frhf_position:.4f}.png', dpi=300)
            print('SaveFig: ', SaveRootPath + f'SuperGaussian_fit_{frhf_position:.4f}.png')
            plt.close()
        else:
            None

    return fig, ax


def plot_spline_fit(wavelength, signal, spline_x, spline_y, peak_idx,
                    fitted_peak, frhf_position):
    """
    三次样条插值拟合绘图
    
    参数:
    ----------
    wavelength : array_like
        波长数据
    signal : array_like
        归一化信号强度数据
    spline_x : array_like
        样条插值的x坐标
    spline_y : array_like
        样条插值的y坐标
    peak_idx : int
        峰值在spline_x和spline_y中的索引
    fitted_peak : float
        拟合得到的峰值波长位置
    frhf_position : float
        参考波长位置(FRHF)
    
    返回:
    -------
    fig : matplotlib.figure.Figure
        图形对象
    ax : matplotlib.axes.Axes
        坐标轴对象
    """

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(7, 6))

    # 计算偏移量误差
    absolute_offset = abs(fitted_peak - frhf_position)

    # 绘制原始数据点
    ax.plot(wavelength, signal, 'o', color='#1f77b4', markersize=8,
            markerfacecolor='white', markeredgewidth=1.8,
            label='Measured signal', zorder=5, alpha=0.8)

    # 绘制立方样条插值曲线
    ax.plot(spline_x, spline_y, '-', color='k', linewidth=2,
            label='Cubic spline fit', zorder=3, alpha=0.85)

    # 标记拟合峰值
    peak_x = spline_x[peak_idx]
    peak_y = spline_y[peak_idx]

    # 绘制峰值点
    ax.plot(peak_x, peak_y, '+', color='#d62728', markersize=10,
            markerfacecolor='white', markeredgewidth=2,
            label='Fitted peak', zorder=6)

    # 添加垂直线标记峰值位置
    ax.axvline(x=peak_x, color='#d62728', linestyle='--',
               linewidth=1, alpha=0.5, zorder=2)
    ax.axhline(y=peak_y, color='#d62728', linestyle='--',
               linewidth=1, alpha=0.5, zorder=2)

    # 绘制FRHF参考线
    ax.axvline(x=frhf_position, color='#9467bd', linestyle='--',
               linewidth=1.5, alpha=0.85, label='FRHF reference', zorder=4)

    # 设置坐标轴范围
    data_min_x = min(np.min(wavelength), np.min(spline_x))
    data_max_x = max(np.max(wavelength), np.max(spline_x))
    data_min_y = min(np.min(signal), np.min(spline_y))
    data_max_y = max(np.max(signal), np.max(spline_y))

    x_margin = 0.05 * (data_max_x - data_min_x)
    y_margin = 0.08 * (data_max_y - data_min_y)

    ax.set_xlim(data_min_x - x_margin, data_max_x + x_margin)
    ax.set_ylim(data_min_y - y_margin, data_max_y + 2 * y_margin)

    # 设置坐标轴标签
    ax.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized intensity', fontsize=12, fontweight='bold')

    # 设置刻度
    ax.tick_params(axis='both', which='major', length=6, width=1.2, labelsize=11)
    ax.tick_params(axis='both', which='minor', length=3, width=0.8)

    # 添加次要刻度
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.2)

    info_text = (
        f'FRHF reference: {frhf_position:.4f} nm\n'
        f'Fitted peak:     {fitted_peak:.4f} nm\n'
        f'Absolute residual:     {absolute_offset:.4f} nm'
    )

    # 创建文本框
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor='#2ca02c', linewidth=1.5, alpha=0.9)

    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=12,
            fontfamily='Times New Roman', verticalalignment='top',
            horizontalalignment='left', bbox=bbox_props, zorder=7)  # monospace

    # 添加样条拟合参数信息
    # 计算样条在峰值点的导数
    # from scipy.interpolate import CubicSpline
    # cs = CubicSpline(spline_x, spline_y)
    # derivative_at_peak = cs(peak_x, 1)  # 一阶导数

    # param_text = (
    #     f'Spline fit details:\n'
    #     f'Peak intensity: {peak_y:.4f}\n'
    #     f'Derivative at peak: {derivative_at_peak:.2e}\n'
    #     f'Data points: {len(wavelength)}\n'
    #     f'Spline points: {len(spline_x)}'
    # )

    # ax.text(0.97, 0.03, param_text, transform=ax.transAxes, fontsize=10,
    #         fontfamily='monospace', verticalalignment='bottom',
    #         horizontalalignment='right',
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
    #                  edgecolor="gray", linewidth=1.2, alpha=0.9),
    #         zorder=7)

    # 添加图例
    legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
                       edgecolor='black', fancybox=False, frameon=True)
    legend.get_frame().set_linewidth(1.2)

    # 启用数学文本格式
    ax.ticklabel_format(useMathText=True)

    # 设置标题
    # ax.set_title('Cubic Spline Interpolation for Peak Detection', 
    #              fontsize=14, fontweight='bold', pad=15)

    # 调整布局
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.92)

    if IsSaveFlag:
        fig.savefig(SaveRootPath + f'Spline_fit_{frhf_position:.4f}.png', dpi=300)
        print('SaveFig: ', SaveRootPath + f'Spline_fit_{frhf_position:.4f}.png')
        plt.close()

    return fig, ax


def plot_centroid_fit(wavelength, signal, frhf_position, centroid_position):
    """
    质心法绘图
    
    参数:
    ----------
    wavelength : array_like
        波长数据
    signal : array_like
        信号强度数据
    frhf_position : float
        FRHF参考波长位置
    centroid_position : float
        质心位置
    
    返回:
    -------
    fig : matplotlib.figure.Figure
        图形对象
    ax : matplotlib.axes.Axes
        坐标轴对象
    """

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(7, 6))

    # 计算偏移量误差
    absolute_offset = abs(centroid_position - frhf_position)

    # 绘制原始数据点
    ax.plot(wavelength, signal, 'o-k', linewidth=2, markersize=8,
            markerfacecolor='white', markeredgewidth=1.8, markeredgecolor='#1f77b4',
            label='Normalized signal', zorder=5, alpha=0.8)

    # 为每个数据点绘制垂直线
    for wl_i, rad_i in zip(wavelength, signal):
        ax.vlines(wl_i, 0, rad_i, color='#1f77b4', linestyle='--',
                  linewidth=1, alpha=0.3, zorder=2)

    # 绘制质心位置垂直线
    ax.vlines(centroid_position, 0, 1, color='#d62728', linewidth=1.5,
              label='Centroid position', zorder=3, alpha=0.9)

    # 绘制FRHF参考线
    ax.vlines(frhf_position, 0, 1, color='#9467bd', linestyle='--',
              linewidth=1.5, label='FRHF reference', zorder=4, alpha=0.9)

    # 标记FRHF位置
    ax.plot(frhf_position, 1, 's', color='#9467bd', markersize=8,
            markerfacecolor='white', markeredgewidth=2.0,
            zorder=6, alpha=0.9)

    # 标记质心位置
    ax.plot(centroid_position, 1, 'v', color='#d62728', markersize=8,
            markerfacecolor='white', markeredgewidth=2.0,
            zorder=6, alpha=0.9)

    # 设置坐标轴范围
    x_min, x_max = np.min(wavelength), np.max(wavelength)
    x_margin = 0.05 * (x_max - x_min)

    ax.set_xlim(x_min - x_margin, x_max + x_margin)
    ax.set_ylim(-0.05, 1.1)  # 信号归一化到[0,1]，留出一些空间

    # 设置坐标轴标签
    ax.set_xlabel('Wavelength (nm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized intensity', fontsize=12, fontweight='bold')

    # 设置刻度
    ax.tick_params(axis='both', which='major', length=6, width=1.2, labelsize=11)
    ax.tick_params(axis='both', which='minor', length=3, width=0.8)

    # 添加次要刻度
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.2)

    info_text = (
        f'FRHF reference: {frhf_position:.4f} nm\n'
        f'Centroid position: {centroid_position:.4f} nm\n'
        f'Absolute residual: {absolute_offset:.4f} nm'
    )

    # 创建文本框
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor='#2ca02c', linewidth=1.5, alpha=0.9)

    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=12,
            fontfamily='Times New Roman', verticalalignment='top',
            horizontalalignment='left', bbox=bbox_props, zorder=7)  # monospace

    # 添加数据统计信息
    # stats_text = (
    #     f'Data statistics:\n'
    #     f'Data points: {len(wavelength)}\n'
    #     f'Signal range: [{np.min(signal):.3f}, {np.max(signal):.3f}]\n'
    #     f'Mean signal: {np.mean(signal):.3f}\n'
    #     f'Std signal: {np.std(signal):.3f}'
    # )

    # ax.text(0.97, 0.97, stats_text, transform=ax.transAxes, fontsize=10,
    #         fontfamily='monospace', verticalalignment='top',
    #         horizontalalignment='right',
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
    #                  edgecolor="gray", linewidth=1.2, alpha=0.9),
    #         zorder=7)

    # 添加图例
    legend = ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
                       edgecolor='black', fancybox=False, frameon=True)
    legend.get_frame().set_linewidth(1.2)

    # 设置标题
    # ax.set_title('Signal Analysis with Centroid Detection', 
    #              fontsize=14, fontweight='bold', pad=15)

    # 启用数学文本格式
    ax.ticklabel_format(useMathText=True)

    # 调整布局
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.92)

    if IsSaveFlag:
        fig.savefig(SaveRootPath + f'Centroid_fit_{frhf_position:.4f}.png', dpi=300)
        print('SaveFig: ', SaveRootPath + f'Centroid_fit_{frhf_position:.4f}.png')
        plt.close()

    return fig, ax


if __name__ == '__main__':
    # all_frhf_position()
    # all_frhf_system_error(sys_error())
    # sys_error()
    # random_error()
    # all_frhf_Random_error(random_error())
    # all_frhf_position_Rm()

    # offset_by_Wldeviation(1)
    for i in range(4):
        offset_by_Wldeviation_sigle(i)

    # offset_RemoveSysError_combined()
    # offset_RemoveSysError()

    # offset_PeakSeek_Algorithm(True)

    # super_gaussian_ilsn_variation()

    # offset_param_change(3, 'Nsr')
    # for i in [0, 1, 2, 3]:
    #     offset_random(i, 'SNR', False)
    #     offset_random(i, 'Uncertainty', False)
