import math
import matplotlib.pyplot as plt
import RC_Stat
import RC_define
import m_ils
import numpy as np
import pandas as pds
import os
import matplotlib as mpl
from matplotlib.ticker import AutoMinorLocator
from matplotlib.ticker import MaxNLocator
from matplotlib import colors
import matplotlib.ticker as ticker
from matplotlib.ticker import MaxNLocator, FormatStrFormatter, MultipleLocator
from matplotlib import colors, gridspec
from matplotlib.lines import Line2D

SAVE_FALG = True

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams.update({
    "font.family": "serif",  # 衬线字体（学术期刊常用）
    "font.size": 12,  # 正文字号
    "axes.labelsize": 14,  # 坐标轴标签字号
    "axes.titlesize": 14,  # 标题字号
    "axes.linewidth": 1.2,  # 坐标轴线宽
    "xtick.direction": "in",  # 刻度线朝内
    "ytick.direction": "in",
    "xtick.major.size": 5,  # 主刻度长度
    "ytick.major.size": 5,
    "xtick.minor.visible": True,  # 显示次刻度
    "ytick.minor.visible": True,
    "grid.color": "0.85",  # 浅灰色网格
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
})

# Map配色方案
colors_RelError = ['#061c73', '#1d68a9', '#4dacd1', '#92c3d9', '#d4e2d8', '#f9b77b', '#e66216', '#980f00']
colors_snr = ['#313695', '#4575b4', '#74add1', '#abd9e9', '#e0f3f8', '#ffffbf', '#fee090', '#fdae61', '#f46d43',
              '#d73027', '#a50026']
# Line配色方案
colors_line = ["#4E79A7",  # 蓝
               "#F28E2B",  # 橙
               "#B07AA1",  # 紫
               "#E15759",  # 红
               "#76B7B2",  # 青
               "#59A14F",  # 绿
               "#EDC948",  # 黄

               ]
colors_line_spec = [
    '#332288',  # 深蓝紫
    '#117733',  # 森林绿
    '#44AA99',  # 蓝绿色
    '#DDCC77',  # 沙黄
    '#CC6677'  # 玫瑰红
]

markers_line = [
    's',
    'v',
    'o',
    '^',
    'x',
    '+',
    '1'
]

m_xlable_list = [r'$\delta_{g_{1}}$ (%)', r'$\delta_{b}$ (%)', r'$INL^{±}$ (%)',
                 r'$\delta_{dark}$ (%)', r'$\delta_{rel}$ (%)', r'ILSn',
                 r'bulgeIndex (%)', r'depressIndex (%)', r'$\Delta\lambda_{c}$ (pm)', r'$\Delta{FWHM}$ (pm)']


# 不同SZA、Albedo下, RelError-offset_level曲线
def line_RelError(x, y_groups, labels, _title, _type):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i in range(len(y_groups)):
        for j in range(len(y_groups[0])):
            # ax.plot(x, y_groups[i][j], lw=0.5, markersize=5, color=colors_line[i], label=labels[i][j],
            #         marker=markers_line[j])

            ax.plot(x, y_groups[i][j], lw=0.5, markersize=5, color=colors_line_spec[j], label=labels[i][j],
                    marker=markers_line[i])

    # ax.axhline(1, color="black", linestyle="--", linewidth=1.2, alpha=0.8, zorder=0)
    # ax.axvline(0, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    # ax.set_xlim(-5, 5)
    # ax.set_ylim(0.95, np.max(np.asarray(y_groups))*1.1)

    xlable_list = m_xlable_list
    ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)

    ax.set_ylabel(r'$\gamma_{\Delta XCO_2}$', labelpad=10)
    ax.set_ylim(bottom=0.98)
    if _type == 0:
        ax.set_ylim(bottom=0.999)
        ax.set_ylim(top=1.02)
    if _type == 9:
        ax.set_ylim(bottom=0.95)

    # ax.set_ylim(bottom=-0.05)
    # if _type==0:
    #     ax.set_ylim(bottom=-0.001)
    #     ax.set_ylim(top=0.06)
    # ax.set_ylabel(r'$\delta_{\Delta XCO_2}$ (ppm)', labelpad=10)

    # 次刻度设置
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    # 网格线（仅主刻度）
    ax.grid(True, which="major")

    # 创建复合图例(SZA=30,70; Albedo=0.05,0.2,0.4,0.5)
    legend_elements = []
    # 添加SZA图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s',
                                      markersize=0, label='SZA'))
    # legend_elements.append(Line2D([0], [0], color=colors_line[0], lw=2, label='30°'))
    # legend_elements.append(Line2D([0], [0], color=colors_line[1], lw=2, label='70°'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[0], lw=2, label='30°'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[1], lw=2, label='70°'))
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    # 添加Albedo图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s',
                                      markersize=0, label='Albedo'))
    # legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[0],
    #                               linestyle='None', markersize=8, label='0.05'))
    # legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[1],
    #                               linestyle='None', markersize=8, label='0.2'))
    # legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[2],
    #                               linestyle='None', markersize=8, label='0.4'))
    # legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[3],
    #                               linestyle='None', markersize=8, label='0.6'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[0], marker='None', lw=2,
                                  markersize=8, label='0.05'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[1], marker='None', lw=2,
                                  markersize=8, label='0.2'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[2], marker='None', lw=2,
                                  markersize=8, label='0.4'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[3], marker='None', lw=2,
                                  markersize=8, label='0.6'))
    # 创建复合图例
    plt.legend(handles=legend_elements, loc='best', framealpha=1.0,
               # bbox_to_anchor=(0.25, 0.98),     # bbox_to_anchor=(0.40, 0.98),
               ncol=2,
               fontsize=10)
    if _type == 4:
        plt.legend(handles=legend_elements, loc='best', framealpha=1.0,
                   bbox_to_anchor=(0.40, 0.98),  # bbox_to_anchor=(0.40, 0.98),
                   ncol=2,
                   fontsize=10)
    plt.text(
        x=0.99,
        y=1.07,
        s='(b)',
        transform=plt.gca().transAxes,
        fontsize=22,
        family='serif',  # 字体
        verticalalignment='top',
        horizontalalignment='right'
    )

    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_RelError_line.png".format(_title), bbox_inches="tight", dpi=300)
    plt.tight_layout()
    plt.show()


# 不同SZA、Albedo下, RelError-offset_level曲线
def line_ReTSNR2(x, y_groups, labels, _title, _type):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i in range(len(y_groups)):
        for j in range(len(y_groups[0])):
            ax.plot(x, y_groups[i][j], lw=0.5, markersize=5, color=colors_line_spec[j], label=labels[i][j],
                    marker=markers_line[i])

            # ax.plot(x, y_groups[i][j], markers_line[i], markersize=5, color=colors_line_spec[j], label=labels[i][j])

    xlable_list = m_xlable_list
    ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)
    ax.set_ylabel(r'$\gamma_{snr}$', labelpad=10)
    if _type == 0:
        ax.set_ylim(bottom=0.97)
    ax.set_ylim(top=1.00)
    # 次刻度设置
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    # 网格线（仅主刻度）
    ax.grid(True, which="major")

    # 创建复合图例(SZA=30,70; Albedo=0.05,0.2,0.4,0.5)
    legend_elements = []
    # 添加SZA图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', markersize=0, label='SZA'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[0], lw=2, label='30°'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[1], lw=2, label='70°'))
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    # 添加Albedo图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', markersize=0, label='Albedo'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[0], marker='None', lw=2,
                                  markersize=8, label='0.05'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[1], marker='None', lw=2,
                                  markersize=8, label='0.2'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[2], marker='None', lw=2,
                                  markersize=8, label='0.4'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[3], marker='None', lw=2,
                                  markersize=8, label='0.6'))
    # 创建复合图例
    plt.legend(handles=legend_elements, loc='best', framealpha=1.0,
               # bbox_to_anchor=(0.25, 0.98),  # bbox_to_anchor=(0.40, 0.98),
               ncol=2,
               fontsize=10)

    plt.text(
        x=0.99,
        y=1.07,
        s='(a)',
        transform=plt.gca().transAxes,
        fontsize=22,
        family='serif',  # 字体
        verticalalignment='top',
        horizontalalignment='right'
    )

    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_ReTSNR_line.png".format(_title), bbox_inches="tight", dpi=300)
    plt.tight_layout()
    plt.show()


# 不同SZA、Albedo下, SubError-offset_level曲线
def line_SubError(x, y_groups, labels, _title, _type):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i in range(len(y_groups)):
        for j in range(len(y_groups[0])):
            ax.plot(x, y_groups[i][j], lw=0.5, markersize=5, color=colors_line_spec[j], label=labels[i][j],
                    marker=markers_line[i])     #, linestyle='None'

            # ax.plot(x, y_groups[i][j], markers_line[i], markersize=5, color=colors_line_spec[j], label=labels[i][j])

    xlable_list = m_xlable_list
    ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)
    ax.set_ylabel(r'$\delta_{\Delta_{XCO_{2}}}$ (ppm)', labelpad=10)
    # if _type ==0:
    #     ax.set_ylim(bottom=0.97)
    # ax.set_ylim(top=1.00)
    # 次刻度设置
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    # 网格线（仅主刻度）
    ax.grid(True, which="major")

    # 创建复合图例(SZA=30,70; Albedo=0.05,0.2,0.4,0.5)
    legend_elements = []
    # 添加SZA图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', markersize=0, label='SZA'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[0], lw=2, label='30°'))
    legend_elements.append(Line2D([0], [0], color='black', marker=markers_line[1], lw=2, label='70°'))
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔
    # 添加Albedo图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', markersize=0, label='Albedo'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[0], marker='None', lw=2,
                                  markersize=8, label='0.05'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[1], marker='None', lw=2,
                                  markersize=8, label='0.2'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[2], marker='None', lw=2,
                                  markersize=8, label='0.4'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[3], marker='None', lw=2,
                                  markersize=8, label='0.6'))
    # 创建复合图例
    plt.legend(handles=legend_elements, loc='best', framealpha=1.0,
               # bbox_to_anchor=(0.25, 0.98),  # bbox_to_anchor=(0.40, 0.98),
               ncol=2,
               fontsize=10)

    plt.text(
        x=0.99,
        y=1.07,
        s='(c)',
        transform=plt.gca().transAxes,
        fontsize=22,
        family='serif',  # 字体
        verticalalignment='top',
        horizontalalignment='right'
    )

    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_SubError_line.png".format(_title), bbox_inches="tight", dpi=300)
    plt.tight_layout()
    plt.show()


# 60SZA、不同Albedo下, TSNR-offset_level曲线
def line_TSNR(x, y_groups, snr_groups, labels, _title, _type):
    fig, ax = plt.subplots(figsize=(8, 6))
    for j in range(len(y_groups[0])):
        ax.plot(x, y_groups[0][j], 's', lw=1, markersize=5, color=colors_line_spec[j], label=labels[0][j])
        if _type == 4:
            ax.plot(0, snr_groups[j][0], 'x', lw=1, markersize=8, color=colors_line_spec[j],
                    label=labels[0][j])
        else:
            ax.plot(x[int(len(x) / 2)], snr_groups[j][0], 'x', lw=1, markersize=8, color=colors_line_spec[j],
                    label=labels[0][j])

    xlable_list = m_xlable_list
    ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)

    # 次刻度设置
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylim(np.min(y_groups) - 50, np.max(snr_groups) + 50)
    # 网格线（仅主刻度）
    ax.grid(True, which="major")

    # 创建复合图例(SZA=30,70; Albedo=0.05,0.2,0.4,0.5)
    legend_elements = []
    # 添加SZA图例项
    legend_elements.append(Line2D([0], [0], color='k', lw=2, marker='x',
                                  linestyle=None, markersize=8, label='SNR'))
    legend_elements.append(Line2D([0], [0], color='k', marker='s', lw=2,
                                  linestyle=None, markersize=8, label='TSNR'))
    legend_elements.append(Line2D([0], [0], color='w', linewidth=0))  # 空行分隔

    # 添加Albedo图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', linestyle=None,
                                      markersize=0, label='Albedo'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[0], marker='s', linestyle=None,
                                  markersize=8, label='0.05'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[1], marker='s', linestyle=None,
                                  markersize=8, label='0.1'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[2], marker='s', linestyle=None,
                                  markersize=8, label='0.2'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[3], marker='s', linestyle=None,
                                  markersize=8, label='0.4'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[4], marker='s', linestyle=None,
                                  markersize=8, label='0.6'))

    # 创建复合图例
    plt.legend(handles=legend_elements, framealpha=1.0,
               bbox_to_anchor=(0.99, 1.01),
               ncol=1,
               fontsize=10)
    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_TSNR_line.png".format(_title), bbox_inches="tight", dpi=300)
    plt.tight_layout()
    plt.show()


# 60SZA、不同Albedo下, TSNR/SNR-offset_level曲线
def line_ReTSNR(x, y_groups, labels, _title, _type):
    fig, ax = plt.subplots(figsize=(8, 6))
    for j in range(len(y_groups[0])):
        ax.plot(x, y_groups[0][j], 's', lw=1, markersize=5, color=colors_line_spec[j], label=labels[0][j])

    xlable_list = m_xlable_list
    ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)

    # 次刻度设置
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    # 网格线（仅主刻度）
    ax.grid(True, which="major")

    # 创建复合图例(SZA=30,70; Albedo=0.05,0.2,0.4,0.5)
    legend_elements = []

    # 添加Albedo图例项
    legend_elements.append(plt.Line2D([0], [0], color='w', marker='s', linestyle=None,
                                      markersize=0, label='Albedo'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[0], marker='s', linestyle=None,
                                  markersize=8, label='0.05'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[1], marker='s', linestyle=None,
                                  markersize=8, label='0.1'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[2], marker='s', linestyle=None,
                                  markersize=8, label='0.2'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[3], marker='s', linestyle=None,
                                  markersize=8, label='0.4'))
    legend_elements.append(Line2D([0], [0], color=colors_line_spec[4], marker='s', linestyle=None,
                                  markersize=8, label='0.6'))

    # 创建复合图例
    plt.legend(handles=legend_elements, framealpha=1.0,
               bbox_to_anchor=(0.99, 1.01),
               ncol=1,
               fontsize=10)
    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_ReTSNR_line.png".format(_title), bbox_inches="tight", dpi=300)
    plt.tight_layout()
    plt.show()


# TSNR_RelError随SZA,offset_level变化热力图, 2*3组Albedo子图
def map_RelError(SZA, Offset, Albedo, Error_list, _type):
    # 创建全局颜色规范(各不同定标不确定类型采用统一颜色条)
    all_errors = np.concatenate([e.ravel() for e in Error_list])
    print(np.max(all_errors))
    vmin = 1.0
    vmax = 5.6
    bounds = np.arange(vmin, vmax + 0.2, 0.15)

    # 创建自定义颜色映射
    n_bins = len(bounds)  # 设置颜色分段数
    cmap = colors.LinearSegmentedColormap.from_list(
        'enhanced_jet',
        colors_RelError,
        N=n_bins)

    # 创建颜色分段边界
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建带颜色条空间的画布
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(2, 3, wspace=0.5, hspace=0.5, right=0.85)
    # 生成坐标网格
    X, Y = np.meshgrid(Offset, SZA)
    # 绘制四个子图
    axs = []
    for i in range(len(Error_list)):
        ax = fig.add_subplot(gs[i])
        axs.append(ax)
        # 绘制热力图
        mesh = ax.pcolormesh(X, Y, Error_list[i], cmap=cmap, norm=norm, )
        # 子图标注
        ax.set_title('Albedo={}'.format(Albedo[i]), fontsize=15, pad=10)
        xlable_list = m_xlable_list
        ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)
        ax.set_ylabel('SZA (deg)', labelpad=3, fontsize=12)
        # 刻度优化
        ax.set_xticks(Offset)
        labels = []
        for idx, x_val in enumerate(Offset):
            if _type == 0:
                if (idx - 1) % 3 == 0:
                    labels.append(f'{x_val:.1f}')
                else:
                    labels.append('')
            elif _type == 1:
                if (idx - 2) % 3 == 0:
                    labels.append(f'{x_val:.0f}')
                else:
                    labels.append('')
            elif _type == 2:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type == 3:
                if (idx - 1) % 2 == 0:
                    labels.append(f'{x_val:.1f}')
                else:
                    labels.append('')
            elif _type == 4:
                if (idx - 1) % 3 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type == 5:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type in [6, 7]:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.3f}')
                else:
                    labels.append('')
            elif _type in [8, 9]:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.0f}')
                else:
                    labels.append('')
        ax.set_xticklabels(labels)

        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(len(SZA)))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    # 添加共享颜色条
    cax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r'$\gamma_{error}$', labelpad=8, fontsize=14)
    cbar.formatter = FormatStrFormatter('%.2f')
    cbar.update_ticks()
    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_RelError_graph.png".format(RC_Stat.TypeName[_type]), bbox_inches="tight",
                    dpi=300)
    plt.show()
    return fig, axs


# TSNR_RelError随SZA,offset_level变化热力图, 3组Albedo子图
def map_part_RelError(SZA, Offset, Albedo, Error_list, _type):
    # 创建全局颜色规范
    all_errors = np.concatenate([e.ravel() for e in Error_list])
    if _type == 0:
        vmin = math.ceil(np.percentile(all_errors, 1) * 10) / 10 - 0.1
        vmax = math.floor(np.percentile(all_errors, 99) * 10) / 10 + 0.04
        bounds = np.arange(vmin, vmax + 0.02, 0.02)
    else:
        vmin = 1.0
        vmax = 5.6
        bounds = np.arange(vmin, vmax + 0.2, 0.15)

    # 创建自定义颜色映射
    n_bins = len(bounds)  # 设置颜色分段数
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_RelError, N=n_bins)
    # 创建颜色分段边界
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建带颜色条空间的画布
    fig = plt.figure(figsize=(14, 3.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.5, hspace=0.5, right=0.85)
    # 生成坐标网格
    X, Y = np.meshgrid(Offset, SZA)
    # 绘制四个子图
    axs = []
    for i in range(len(Error_list)):
        ax = fig.add_subplot(gs[i])
        axs.append(ax)
        # 绘制热力图
        mesh = ax.pcolormesh(X, Y, Error_list[i], cmap=cmap, norm=norm)
        # 子图标注
        ax.set_title('Albedo={}'.format(Albedo[i]), fontsize=15, pad=10)
        xlable_list = m_xlable_list
        ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)
        ax.set_ylabel('SZA (deg)', labelpad=3, fontsize=12)
        # 刻度优化
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(len(SZA)))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    # 添加共享颜色条
    cax = fig.add_axes([0.88, 0.10, 0.02, 0.8])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r'$\gamma_{error}$', labelpad=8, fontsize=14)
    cbar.formatter = FormatStrFormatter('%.2f')
    cbar.update_ticks()
    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_RelError_graph_part.png".format(RC_Stat.TypeName[_type]), bbox_inches="tight",
                    dpi=300)
    plt.show()
    return fig, axs


# TSNR_AbsError随SZA,offset_level变化热力图, 2*3组Albedo子图
def map_AbsError(SZA, Offset, Albedo, Error_list, _type):
    # 创建全局颜色规范
    all_errors = np.concatenate([e.ravel() for e in Error_list])
    vmin = 0.0
    vmax = 6.3
    bounds = np.arange(vmin, vmax + 0.3, 0.3)

    # 创建自定义颜色映射
    n_bins = len(bounds)  # 设置颜色分段数
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_RelError, N=n_bins)
    # 创建颜色分段边界
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建带颜色条空间的画布
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(2, 3, wspace=0.5, hspace=0.5, right=0.85)
    # 生成坐标网格
    X, Y = np.meshgrid(Offset, SZA)
    # 绘制四个子图
    axs = []
    for i in range(len(Error_list)):
        ax = fig.add_subplot(gs[i])
        axs.append(ax)
        # 绘制热力图
        mesh = ax.pcolormesh(X, Y, Error_list[i], cmap=cmap, norm=norm)
        # 子图标注
        ax.set_title('Albedo={}'.format(Albedo[i]), fontsize=15, pad=10)
        xlable_list = m_xlable_list
        ax.set_xlabel(xlable_list[_type], labelpad=3, fontsize=12)
        ax.set_ylabel('SZA (deg)', labelpad=3, fontsize=12)

        # 刻度优化
        ax.set_xticks(Offset)
        labels = []
        for idx, x_val in enumerate(Offset):
            if _type == 0:
                if (idx - 1) % 3 == 0:
                    labels.append(f'{x_val:.1f}')
                else:
                    labels.append('')
            elif _type == 1:
                if (idx - 2) % 3 == 0:
                    labels.append(f'{x_val:.0f}')
                else:
                    labels.append('')
            elif _type == 2:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type == 3:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.1f}')
                else:
                    labels.append('')
            elif _type == 4:
                if (idx - 1) % 3 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type == 5:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type in [6, 7]:
                if (idx-1) % 4 == 0:
                    labels.append(f'{x_val:.2f}')
                else:
                    labels.append('')
            elif _type in [8, 9]:
                if (idx) % 4 == 0:
                    labels.append(f'{x_val:.0f}')
                else:
                    labels.append('')
        ax.set_xticklabels(labels)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_major_locator(MaxNLocator(len(SZA)))
        ax.yaxis.set_minor_locator(ticker.NullLocator())

    # 添加共享颜色条
    cax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r'$XCO_{2}$ Error (ppm)', labelpad=8, fontsize=14)

    ticks = cbar.get_ticks()
    # 保留前7个刻度位置，将最后一个位置改为6.0
    new_ticks = list(ticks[:-1]) + [6.0]
    # 创建对应的标签
    tick_labels = [f'{tick:.1f}' for tick in new_ticks[:-1]]  # 保持前7个标签不变
    tick_labels.append('>6.0')  # 将最后一个标签改为 ">6.0"

    # 设置新的刻度和标签
    cbar.set_ticks(new_ticks)
    cbar.set_ticklabels(tick_labels)

    if SAVE_FALG:
        plt.savefig("./Result_figure/{}_AbsError_graph.png".format(RC_Stat.TypeName[_type]), bbox_inches="tight",
                    dpi=300)
    plt.show()
    return fig, axs


# SNR_XCO2_Error随SZA,ALbedo变化热力图 (_type=1,30)
def map_SNR_XCO2(SZA, Albedo, Error_matrix, _type):
    # 计算颜色范围
    vmin = math.ceil(np.percentile(Error_matrix, 1) * 10) / 10 - 0.1
    vmax = math.floor(np.percentile(Error_matrix, 99) * 10) / 10 + 0.1
    if _type == 1:
        bounds = np.arange(vmin, vmax + 0.1, 0.1)
        tick_interval = 0.4
    else:
        bounds = np.arange(vmin, vmax + 0.1, 0.1)
        tick_interval = 0.2

    # 创建自定义颜色映射
    n_bins = len(bounds) - 1  # 边界数量比分段多1
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_RelError, N=n_bins)
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(8 / 1.5, 6 / 1.5))
    Albedo_str = [str(x) for x in Albedo]
    # 绘制热力图
    mesh = ax.pcolormesh(Albedo_str, SZA, Error_matrix, cmap=cmap, norm=norm, shading='auto')  # 自动处理不同尺寸的网格

    # 添加标题和标签
    ax.set_xlabel('Albedo', labelpad=2, fontsize=12)
    ax.set_ylabel('SZA (deg)', labelpad=2, fontsize=12)

    # 设置刻度
    # ax.xaxis.set_major_locator(MaxNLocator(5))
    # ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.minorticks_off()  # 只显示主刻度刻线

    # 添加颜色条
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label('$XCO_{2}$ Error (ppm)', labelpad=5, fontsize=12)

    # 设置刻度为tick_interval的倍数
    cbar.locator = ticker.MultipleLocator(tick_interval)
    # 设置格式为保留一位小数
    cbar.formatter = ticker.FormatStrFormatter('%.1f')
    cbar.update_ticks()

    # 调整布局
    plt.tight_layout()
    if SAVE_FALG:
        plt.savefig("./Result_figure/SNR_AbsError{}_graph.png".format(_type), bbox_inches="tight", dpi=300)
    plt.show()
    return fig, ax


def map_SNR_XCO2_2(SZA, Albedo, Error_matrix):
    vmin = 0.0
    vmax = 3.2
    bounds = np.arange(vmin, vmax + 0.2, 0.2)

    # 创建自定义颜色映射
    n_bins = len(bounds) - 1  # 边界数量比分段多1
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_RelError, N=n_bins)
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(8 / 1.5, 6 / 1.5))
    Albedo_str = [str(x) for x in Albedo]
    # 绘制热力图
    mesh = ax.pcolormesh(Albedo_str, SZA, Error_matrix, cmap=cmap, norm=norm, shading='auto')  # 自动处理不同尺寸的网格

    # 添加标题和标签
    ax.set_xlabel('Albedo', labelpad=2, fontsize=12)
    ax.set_ylabel('SZA (deg)', labelpad=2, fontsize=12)
    # 设置刻度
    ax.minorticks_off()  # 只显示主刻度刻线
    # 添加颜色条
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label(r'$XCO_{2}$ Error (ppm)', labelpad=8, fontsize=14)

    ticks = cbar.get_ticks()
    # 保留前7个刻度位置，将最后一个位置改为3.0
    new_ticks = list(ticks[:-1]) + [3.0]
    # 创建对应的标签
    tick_labels = [f'{tick:.1f}' for tick in new_ticks[:-1]]  # 保持前7个标签不变
    tick_labels.append('')

    # 设置新的刻度和标签
    cbar.set_ticks(new_ticks)
    cbar.set_ticklabels(tick_labels)

    # 调整布局
    plt.tight_layout()
    if SAVE_FALG:
        plt.savefig("./Result_figure/SNR_AbsError_graph.png", bbox_inches="tight", dpi=300)
    plt.show()
    return fig, ax


# SNR随SZA,ALbedo变化热力图
def map_SNR(SZA, Albedo, Error_matrix):
    # 计算颜色范围
    vmin = math.ceil(np.percentile(Error_matrix, 1) / 100) * 100 - 100
    vmax = math.floor(np.percentile(Error_matrix, 99) / 100) * 100 + 100
    print(vmin, vmax)
    bounds = np.arange(vmin, vmax + 100, 100)

    # 创建自定义颜色映射
    n_bins = len(bounds) - 1  # 边界数量比分段多1
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_snr, N=n_bins)
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(8 / 1.5, 6 / 1.5))
    Albedo_str = [str(x) for x in Albedo]
    # 绘制热力图
    mesh = ax.pcolormesh(Albedo_str, SZA, Error_matrix, cmap=cmap, norm=norm, shading='auto')  # 自动处理不同尺寸的网格

    # 添加标题和标签
    ax.set_xlabel('Albedo', labelpad=2, fontsize=12)
    ax.set_ylabel('SZA (deg)', labelpad=2, fontsize=12)
    # 设置刻度
    # ax.xaxis.set_major_locator(MaxNLocator(5))
    # ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.minorticks_off()  # 只显示主刻度刻线
    # 添加颜色条
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label('SNR', labelpad=5, fontsize=12)

    # 设置刻度为tick_interval的倍数
    tick_interval = 200
    # 使用MultipleLocator确保刻度为tick_interval的倍数
    cbar.locator = ticker.MultipleLocator(tick_interval)

    # 设置格式为保留一位小数
    cbar.formatter = ticker.FormatStrFormatter('%.0f')
    cbar.update_ticks()

    # 调整布局
    plt.tight_layout()
    if SAVE_FALG:
        plt.savefig("./Result_figure/SNR.png", bbox_inches="tight", dpi=300)
    plt.show()
    return fig, ax


# Sync_REL_XCO2随SZA,ALbedo变化热力图
def map_Sync_relError(SZA, Albedo, Error_matrix, Is_Sub=False):
    # 计算颜色范围
    if not Is_Sub:
        vmin = 0.0
        vmax = 6.3
        bounds = np.arange(vmin, vmax + 0.3, 0.3)
    else:
        vmin = 0.0
        vmax = 3.2
        bounds = np.arange(vmin, vmax + 0.2, 0.2)

    # 创建自定义颜色映射
    n_bins = len(bounds) - 1  # 边界数量比分段多1
    cmap = colors.LinearSegmentedColormap.from_list('enhanced_jet', colors_RelError, N=n_bins)
    norm = colors.BoundaryNorm(bounds, cmap.N)

    # 创建图形和坐标轴
    fig, ax = plt.subplots(figsize=(8 / 1.5, 6 / 1.5))
    Albedo_str = [str(x) for x in Albedo]
    # 绘制热力图
    mesh = ax.pcolormesh(Albedo_str, SZA, Error_matrix, cmap=cmap, norm=norm, shading='auto')  # 自动处理不同尺寸的网格

    # 添加标题和标签
    ax.set_xlabel('Albedo', labelpad=2, fontsize=12)
    ax.set_ylabel('SZA (deg)', labelpad=2, fontsize=12)
    # 设置刻度
    # ax.xaxis.set_major_locator(MaxNLocator(5))
    # ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.minorticks_off()  # 只显示主刻度刻线
    # 添加颜色条
    cbar = fig.colorbar(mesh, ax=ax)
    ticks = cbar.get_ticks()
    if not Is_Sub:
        cbar.set_label(r'$XCO_{2}$ Error (ppm)', labelpad=8, fontsize=14)
        # 保留前7个刻度位置，将最后一个位置改为6.0
        new_ticks = list(ticks[:-1]) + [6.0]
        # 创建对应的标签
        tick_labels = [f'{tick:.1f}' for tick in new_ticks[:-1]]  # 保持前7个标签不变
        tick_labels.append('>6.0')  # 将最后一个标签改为 ">6.0"
    else:
        cbar.set_label(r'$\delta_{\Delta_{XCO_{2}}}$ (ppm)', labelpad=8, fontsize=14)
        new_ticks = list(ticks[:-1]) + [3.0]
        tick_labels = [f'{tick:.1f}' for tick in new_ticks[:-1]]  # 保持前7个标签不变
        tick_labels.append('')
    # 设置新的刻度和标签
    cbar.set_ticks(new_ticks)
    cbar.set_ticklabels(tick_labels)

    # 调整布局
    plt.tight_layout()
    if SAVE_FALG:
        if not Is_Sub:
            plt.savefig('./Result_figure/Sync_RelError_graph_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}.png'.format(
                RC_define.Sync_Gain1Offset_level,
                RC_define.Sync_Offset_OffsetLevel,
                RC_define.Sync_Gain2 * 1e11,
                RC_define.Sync_DarkOffset_level,
                RC_define.Sync_RelCal_OffsetLevel), bbox_inches="tight", dpi=300)
        else:
            plt.savefig('./Result_figure/Sync_RelError_sub_graph_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}.png'.format(
                RC_define.Sync_Gain1Offset_level,
                RC_define.Sync_Offset_OffsetLevel,
                RC_define.Sync_Gain2 * 1e11,
                RC_define.Sync_DarkOffset_level,
                RC_define.Sync_RelCal_OffsetLevel), bbox_inches="tight", dpi=300)
    plt.show()
    return fig, ax


def fig_ESNR_TSNR():
    SZA_t = 60
    Albedo_t = 0.05
    TypeName = ['Gain1Offset', 'OffsetOffset', 'Nonlinear', 'DarkDNOffset', 'RelCal']
    OffsetName = [r'$\delta_{g_{1}}$', r'$\delta_{b}$', r'$INL$', r'$\delta_{dark}$', r'$\delta_{rel}$']

    Type_id = 2
    Type = TypeName[Type_id]
    Type_level = [['0.000', '0.020', '0.040', '0.060'],
                  ['0.000', '0.200', '0.400', '0.600'],
                  ['0.00E-11', '0.10E-11', '0.20E-11', '0.40E-11'],
                  ['0.000', '0.001', '0.002', '0.004'],
                  ['0.0004', '0.0010', '0.0020']]
    Gain2_INL = ['0.00000', '0.00063', '0.00126', '0.00253']

    TSNR_t = []
    for level_i in Type_level[Type_id]:
        esnr_fp = RC_define.RootPath + 'XCO{}\\SZA{}_Albedo{}\\CorRadiance\\ILSn_2.50\\{}{}\\B2_ESNR.csv'. \
            format(424.7911, SZA_t, Albedo_t, Type, level_i)
        df = pds.read_table(esnr_fp, sep=',', skiprows=0, header=0).values.transpose()
        TSNR_t.append(df[3])
    Wavelen_t = df[0]
    SNR_t = df[1]

    fig = plt.figure(figsize=(12, 5), dpi=120)
    gs = gridspec.GridSpec(1, 1)
    ax = plt.subplot(gs[0])
    # 绘制多条TSNR曲线
    if Type_id == 4:
        line_tsnr, = ax.plot(Wavelen_t, SNR_t,
                             color=colors_line[0],
                             linewidth=0.5,
                             label="{}={:.2f}%".format(OffsetName[Type_id], 0))
    for i in range(len(Type_level[Type_id])):
        if Type_id == 2:
            line_tsnr, = ax.plot(Wavelen_t, TSNR_t[i],
                                 color=colors_line[i],
                                 linewidth=0.5,
                                 label="{}={:.2f}%".format(OffsetName[Type_id], float(Gain2_INL[i]) * 100))
        else:
            line_tsnr, = ax.plot(Wavelen_t, TSNR_t[i],
                                 color=colors_line[i],
                                 linewidth=0.5,
                                 label="{}={:.1f}%".format(OffsetName[Type_id], float(Type_level[Type_id][i]) * 100))

    # 设置坐标轴属性
    ax.set_ylabel('TSNR', fontsize=12, labelpad=8)
    ax.set_xlabel('Wavelength (nm)', fontsize=12, labelpad=8)
    # ax.set_ylim(bottom=120)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which='both', alpha=0.3)

    # 添加图例
    legend = ax.legend(loc='lower left', frameon=False, handlelength=2)
    for line_in_legend in legend.get_lines():
        line_in_legend.set_linewidth(2.0)  # 设置图例线宽为3

    # 优化布局并保存
    plt.tight_layout(pad=2.0)
    plt.savefig("./Result_figure/{}_ESNR_TSNR_{}_{}.png".format(Type, SZA_t, Albedo_t), bbox_inches="tight", dpi=300)
    plt.show()


def fig_SNR():
    SZA_t = [60]
    Albedo_t = [0.05, 0.1, 0.2, 0.4, 0.6]
    bname = 'B2'
    fig = plt.figure(figsize=(8, 6), dpi=120)
    gs = gridspec.GridSpec(1, 1)
    ax = plt.subplot(gs[0])

    for i in range(len(SZA_t)):
        for j in range(len(Albedo_t)):
            radiance_fp = RC_define.RootPath + 'XCO{}\\SZA{}_Albedo{}\\SNR\\ILSn_2.50\\{}_SNR.csv'. \
                format(424.7911, SZA_t[i], Albedo_t[j], bname)
            df = pds.read_table(radiance_fp, sep=',', skiprows=0, header=0).values.transpose()
            Wavelen_t = df[0]
            SNR_t = df[1]

            line_snr, = ax.plot(Wavelen_t, SNR_t,
                                color=colors_line_spec[i * len(SZA_t) + j],
                                linewidth=0.9,
                                label='{}'.format(Albedo_t[j]))

    # 设置坐标轴属性
    ax.set_ylim(top=1410)
    ax.set_xlabel('Wavelength (nm)', fontsize=12, labelpad=8)
    ax.set_ylabel('SNR', fontsize=12, labelpad=8)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(True, which='major', alpha=0.3)

    # 添加图例
    # legend = ax.legend(loc='upper right', frameon=False, handlelength=2, ncol=2)

    legend = plt.legend(
        loc='upper right',  # 位置：右上角
        frameon=True,  # 显示边框
        fancybox=True,  # 圆角边框
        framealpha=0.8,  # 透明度（0=透明，1=不透明）
        facecolor='white',  # 背景色
        edgecolor='#AAAAAA',  # 边框颜色
        title='Albedo',  # 图例标题
        title_fontsize=10,  # 标题字体大小
        fontsize=9,  # 图例项字体大小
        borderpad=0.6,  # 边框内边距
        labelspacing=0.4,  # 图例项间距
        handlelength=2,  # 图例长度
        ncol=2  # 图例列数
    )
    legend.get_frame().set_linewidth(1)  # 图例边框宽度

    # 优化布局并保存
    plt.tight_layout(pad=2.0)
    plt.savefig("./Result_figure/SNR_{}_{}_{}_.png".format(bname, SZA_t, Albedo_t), bbox_inches="tight", dpi=300)
    plt.show()


def fig_NorRad():
    SZA_t = [60]
    Albedo_t = [0.05, 0.1, 0.2, 0.4, 0.6]
    bname = 'B2'
    fig = plt.figure(figsize=(12, 5), dpi=120)
    gs = gridspec.GridSpec(1, 1)
    ax = plt.subplot(gs[0])

    for i in range(len(SZA_t)):
        for j in range(len(Albedo_t)):
            radiance_fp = RC_define.RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_2.50\\Normal_0.00000\\{}_Radiance.csv'. \
                format(424.7911, SZA_t[i], Albedo_t[j], bname)
            df = pds.read_table(radiance_fp, sep=',', skiprows=0, header=0).values.transpose()
            Wavelen_t = df[0]
            Rad_t = df[1]
            Pho_t = df[2]
            NorRad_t = df[3] / (2 * math.pi)  # sciatran solar=unity
            Trans_t = df[5]

            line_rad, = ax.plot(Wavelen_t, NorRad_t,
                                color=colors_line_spec[i * len(SZA_t) + j],
                                linewidth=0.9,
                                label='{}'.format(Albedo_t[j]))

    # 设置坐标轴属性
    ax.set_ylim(-0.005, 0.11)
    ax.set_xlabel('Wavelength (nm)', fontsize=12, labelpad=8)
    ax.set_ylabel('I/F', fontsize=12, labelpad=8)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(True, which='major', alpha=0.3)

    # 添加图例
    # legend = ax.legend(loc='upper right', frameon=False, handlelength=2, ncol=2)

    legend = plt.legend(
        loc='upper right',  # 位置：右上角
        frameon=True,  # 显示边框
        fancybox=True,  # 圆角边框
        framealpha=0.8,  # 透明度（0=透明，1=不透明）
        facecolor='white',  # 背景色
        edgecolor='#AAAAAA',  # 边框颜色
        title='Albedo',  # 图例标题
        title_fontsize=10,  # 标题字体大小
        fontsize=9,  # 图例项字体大小
        borderpad=0.6,  # 边框内边距
        labelspacing=0.4,  # 图例项间距
        handlelength=2,  # 图例长度
        ncol=2  # 图例列数
    )
    legend.get_frame().set_linewidth(1)  # 图例边框宽度

    # 优化布局并保存
    plt.tight_layout(pad=2.0)
    plt.savefig("./Result_figure/NorRad_{}_{}_{}_.png".format(bname, SZA_t, Albedo_t), bbox_inches="tight", dpi=300)
    plt.show()


# 不同阶次超高斯
def fig_super_gaussian():
    x = np.arange(1610 - 0.2, 1610 + 0.2 + 0.002, 0.002)
    # x = np.arange(- 0.2, 0.2 + 0.002, 0.002)
    plt.figure(figsize=[10, 6])
    for n in np.arange(2, 3, 0.2):
        y = m_ils.super_gaussian(x, [1, 1610, 0.07, n])
        plt.plot(x, y, '-', linewidth=0.8, markersize=2, label='n=%.1f' % n)
    plt.legend()
    plt.show()


# 顶部凹陷超高斯
def fig_ModGauss_TopDepress():
    x = np.arange(- 0.2, 0.2 + 0.002, 0.002)
    plt.figure(figsize=[8, 5])
    param_i = [1, 0, 0.07, 2.5]
    y_i = m_ils.super_gaussian(x, param_i)
    plt.plot(x, y_i, '-', linewidth=0.5, markersize=2, label='origin')

    for a_i in [0.01 + 0.005 * i for i in np.arange(0, 16, 4)]:
        param_m = [a_i, 0.002, 0.05 * 0.07, 2]
        y_top, index = m_ils.ModGauss_TopDepress(x, param_i, param_m)
        plt.plot(x, y_top, '-', linewidth=0.8, markersize=2, label='%.3f%%' % (index * 100))
        plt.legend()
    plt.show()


# 底部凸起超高斯
def fig_ModGauss_BottomBulge():
    x = np.arange(- 0.2, 0.2 + 0.001, 0.001)
    plt.figure(figsize=[5, 5])
    param_i = [1, 0, 0.07, 2.5]
    y_i = m_ils.super_gaussian(x, param_i)
    plt.plot(x, y_i, '-', linewidth=0.5, markersize=2, label='origin')

    for a_i in [0.05 + 0.005 * i for i in np.arange(0, 16, 4)]:
        param_m = [a_i, 0, 1.5 * 0.07, 2.5]
        y_top, index = m_ils.ModGauss_BottomBulge(x, param_i, param_m)
        y_top_t, index_t = m_ils.ModGauss_BottomBulge(np.arange(- 0.2, 0.2 + 0.002, 0.002), param_i, param_m)
        plt.plot(x, y_top, '-', linewidth=1, markersize=2, label='%.2f%%' % (index_t * 100))
        plt.legend()
    plt.tight_layout()
    plt.show()


RegionType = RC_define.RegionType
RootPath = RC_define.RootPath
if __name__ == '__main__':
    fig_ESNR_TSNR()
    # fig_NorRad()
    # fig_SNR()
    # snr = pds.read_table(r'./Result_data_new/SNR_Aver.csv', header=0, index_col=0, sep=',').values
    # xco2_error = pds.read_table(r'./Result_data_new/SNR_XCO2Error.csv', header=0, index_col=0, sep=',').values
    # plt.figure(figsize=[9,6])
    # plt.plot(snr, xco2_error, 'rx')
    # plt.xlabel('SNR', fontsize=14)
    # plt.ylabel(r'$XCO_{2}$ Error (ppm)', fontsize=14)
    # plt.grid(True, which="major")
    # plt.tight_layout(pad=2.0)
    # plt.show()
