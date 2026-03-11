import os
import numpy as np
import pandas as pds
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import sc_define as Def
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter

# ==========================================
#  全局排版配置 (保留你的原始设置)
# ==========================================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams.update({
    'font.family': 'SimHei',
    'axes.unicode_minus': False,
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'legend.edgecolor': 'black',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

SaveRootPath = r'D:\博士毕业论文\插图\第四章\\'
IsSaveFlag = True

Band_Resolution = Def.FWHM_Cal_List
c = 299792458.0  # 真空光速 (m/s)
# 计算真正的中心波长
Band_centralWL = [begWL + width / 2.0 for begWL, width in zip(Def.Wl_Beg_Cal_List, Def.Seg_W_Cal_List)]
dv_max = 50
dv_array = np.linspace(-dv_max, dv_max, 500)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


# ==========================================
#  函数 1：绘制绝对波长误差
# ==========================================
def plot_doppler_absolute_error():
    fig, ax = plt.subplots(figsize=(6, 5))
    line_styles = ['-', '-.', ':', '--']

    for i, (name, wl) in enumerate(zip(Def.Band_FullName, Band_centralWL)):
        dlambda_abs = wl * (dv_array / c) * 1e3     # 转换为pm
        ax.plot(dv_array, dlambda_abs, label=name, color=colors[i],
                linestyle=line_styles[i], linewidth=1.8)

        # 极值点打点标识
        err_th = wl * (dv_max / c) * 1e3     # 转换为pm
        err_minus_th = wl * (-dv_max / c) * 1e3     # 转换为pm
        ax.plot([dv_max, -dv_max], [err_th, err_minus_th], 'ko', markersize=4)

    ax.set_xlabel(r'LOS Velocity Error, $\mathrm{\delta} v$ (m/s)',  fontsize=12)
    ax.set_ylabel(r'Residual Doppler Shift, $\mathrm{\delta} \lambda$ (pm)', fontsize=12)

    ax.axhline(0, color='gray', linestyle='-', linewidth=1, alpha=0.6)
    ax.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.6)
    ax.legend(loc='upper left', fontsize=10)

    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.7, color='#D5D8DC')
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.5, color='#D5D8DC')
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    plt.tight_layout()

    if IsSaveFlag:
        save_path = os.path.join(SaveRootPath, '谱段残余多普勒频移随相对速度误差变化.png')
        plt.savefig(save_path)
        print(f"绝对误差图已保存至: {save_path}")
    plt.show()


def plot_doppler_relative_error():
    fig, ax = plt.subplots(figsize=(6, 5))

    line_styles = ['-', '-', ':', '--']
    line_widths = [2.0, 4.5, 2.0, 1.5]
    alphas = [1.0, 0.4, 1.0, 1.0]
    markers = [None, None, None, 'o']

    for i, (name, wl, res) in enumerate(zip(Def.Band_FullName, Band_centralWL, Band_Resolution)):
        dv_array = np.linspace(0, dv_max, 500)
        dlambda_abs = wl * (dv_array / c)
        dlambda_rel = (np.abs(dlambda_abs) / res) * 100     # 转换为相对于FWHM百分比

        ax.plot(dv_array, dlambda_rel, label=name, color=colors[i],
                linestyle=line_styles[i], linewidth=line_widths[i],
                alpha=alphas[i], marker=markers[i], markevery=40, markersize=5)

    ax.set_xlabel(r'Absolute LOS Velocity Error $|\mathrm{\delta} v|$ (m/s)', fontsize=12)
    ax.set_ylabel(r'Relative Error to FWHM (%)',  fontsize=12)

    # ==========================================
    # 核心修改：引入 0.1%FWHM 的严格误差分配阈值
    # ==========================================
    strict_threshold = 0.1

    # 绘制阈值线
    ax.axhline(strict_threshold, color='grey', linewidth=1.2, linestyle='--',
               alpha=0.9, label=f'{strict_threshold}% FWHM')

    # 使用浅色填充安全区域，增强视觉表现力
    ax.fill_between(dv_array, 0, strict_threshold, color='lightgreen', alpha=0.15)

    # 动态调整 Y 轴显示范围，让焦点集中在 0 ~ 0.8% 之间，放大细节
    ax.set_ylim(0, max(dlambda_rel.max() * 1.1, strict_threshold * 2))

    # ==========================================

    ax.legend(loc='upper left',fontsize=10)

    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.7, color='#D5D8DC')
    ax.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.5, color='#D5D8DC')
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    plt.tight_layout()

    if IsSaveFlag:
        save_path = os.path.join(SaveRootPath, '谱段残余多普勒频移(相对FWHM)随相对速度误差变化.png')
        plt.savefig(save_path)
        print(f"严格阈值相对误差图已保存至: {save_path}")
    plt.show()


def plot_doppler_error_combined():
    # 设定适合双子图的画幅 (宽度: 12, 高度: 5.5，非常适合 A4 纸排版)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    # ==========================================
    # 子图 (a)：绘制绝对波长误差 (残余多普勒频移)
    # ==========================================
    # 生成包含正负方向的速度误差数组
    dv_array_a = np.linspace(-dv_max, dv_max, 500)
    line_styles_a = ['-', '-.', ':', '--']

    for i, (name, wl) in enumerate(zip(Def.Band_FullName, Band_centralWL)):
        dlambda_abs = wl * (dv_array_a / c) * 1e3  # 转换为 pm
        ax1.plot(dv_array_a, dlambda_abs, label=name, color=colors[i],
                 linestyle=line_styles_a[i], linewidth=1.8)

        # 极值点打点标识
        err_th = wl * (dv_max / c) * 1e3
        err_minus_th = wl * (-dv_max / c) * 1e3
        ax1.plot([dv_max, -dv_max], [err_th, err_minus_th], 'ko', markersize=4)

    ax1.set_xlabel(r'LOS Velocity Error, $\mathrm{\delta} v$ (m/s)', fontsize=12)
    ax1.set_ylabel(r'Residual Doppler Shift, $\mathrm{\delta} \lambda$ (pm)', fontsize=12)
    ax1.set_title('(a)', fontsize=16, pad=10, fontweight='bold')  # 标注子图 (a)

    ax1.axhline(0, color='gray', linestyle='-', linewidth=1, alpha=0.6)
    ax1.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.6)
    ax1.legend(loc='upper left', fontsize=10)

    ax1.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.7, color='#D5D8DC')
    ax1.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.5, color='#D5D8DC')
    ax1.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax1.yaxis.set_minor_locator(AutoMinorLocator(5))

    # ==========================================
    # 子图 (b)：绘制相对 FWHM 误差 (绝对值单侧展开)
    # ==========================================
    line_styles_b = ['-', '-', ':', '--']
    line_widths_b = [2.0, 4.5, 2.0, 1.5]
    alphas_b = [1.0, 0.4, 1.0, 1.0]
    markers_b = [None, None, None, 'o']

    # 仅生成正向绝对值的速度误差数组
    dv_array_b = np.linspace(0, dv_max, 500)

    for i, (name, wl, res) in enumerate(zip(Def.Band_FullName, Band_centralWL, Band_Resolution)):
        dlambda_abs_b = wl * (dv_array_b / c)
        dlambda_rel = (np.abs(dlambda_abs_b) / res) * 100  # 转换为相对于FWHM百分比

        ax2.plot(dv_array_b, dlambda_rel, label=name, color=colors[i],
                 linestyle=line_styles_b[i], linewidth=line_widths_b[i],
                 alpha=alphas_b[i], marker=markers_b[i], markevery=40, markersize=5)

    ax2.set_xlabel(r'Absolute LOS Velocity Error $|\mathrm{\delta} v|$ (m/s)', fontsize=12)
    ax2.set_ylabel(r'Relative Error to FWHM (%)', fontsize=12)
    ax2.set_title('(b)', fontsize=16, pad=10, fontweight='bold')  # 标注子图 (b)

    # 引入 0.1%FWHM 的严格误差分配阈值
    strict_threshold = 0.1

    ax2.axhline(strict_threshold, color='grey', linewidth=1.2, linestyle='--',
                alpha=0.9, label=f'{strict_threshold}% FWHM')
    ax2.fill_between(dv_array_b, 0, strict_threshold, color='lightgreen', alpha=0.15)

    # 动态获取 Y 轴最大值，防止数据越界
    max_dlambda_rel = max([(wl * (dv_max / c) / res) * 100 for wl, res in zip(Band_centralWL, Band_Resolution)])
    ax2.set_ylim(0, max(max_dlambda_rel * 1.1, strict_threshold * 2))

    ax2.legend(loc='upper left', fontsize=10)

    ax2.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.7, color='#D5D8DC')
    ax2.grid(True, which='minor', linestyle=':', linewidth=0.3, alpha=0.5, color='#D5D8DC')
    ax2.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax2.yaxis.set_minor_locator(AutoMinorLocator(5))

    # ==========================================
    # 布局优化与图片导出
    # ==========================================
    plt.tight_layout(pad=2.0)  # 增加 pad 防止两张图的刻度和标签粘连

    if IsSaveFlag:
        os.makedirs(SaveRootPath, exist_ok=True)
        # 统一命名，方便在论文中直接以一个 Figure 引用
        save_path = os.path.join(SaveRootPath, '多普勒频移校正残差综合分析.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"合并后的双子图已成功保存至: {save_path}")

    plt.show()


def plot_doppler_shift_all_channels():
    v_los = 7.5*1e3
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))  # 稍微加宽画幅容纳双Y轴
    axs = axs.flatten()

    for i in range(4):
        name = Def.Band_FullName[i]
        wl_beg = Def.Wl_Beg_Cal_List[i]
        width = Def.Seg_W_Cal_List[i]
        res = Band_Resolution[i]
        color = colors[i]

        # 波长数组与多普勒频移计算
        wl_array = np.linspace(wl_beg, wl_beg + width, 500)
        doppler_shift = wl_array * (v_los / c)

        # 计算中心波长及其频移量 (代表传统单点校正)
        wl_center = wl_beg + width / 2.0
        shift_center = wl_center * (v_los / c)
        shift_center_by_res = wl_center * (v_los / c) / res *100

        # === 绘制主坐标系 (左 Y 轴: 绝对频移 nm) ===
        ax1 = axs[i]

        # 真实多普勒频移曲线 (斜线)
        line1, = ax1.plot(wl_array, doppler_shift, color=color, label='Wavelength-dependent Shift')

        # 突出标注中心波长点
        ax1.plot(wl_center, shift_center, marker='o', markersize=6, color='black',
                 zorder=5, label=r'Center Wavelength $\lambda_c$')

        # 绘制贯穿中心波长的十字辅助线 (浅灰色虚线)
        ax1.axvline(wl_center, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)
        ax1.axhline(shift_center, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)

        # ==========================================
        # 新增标注：在中心波长虚线上方标注具体数值
        # 使用 annotate 和 textcoords='offset points' 确保排版不会重叠
        # ==========================================
        ax1.annotate(f'{shift_center:.5f} nm',
                     xy=(wl_beg, shift_center),
                     xytext=(6, -15),  # 相对中心点向右偏移 6 个像素，向上偏移 6 个像素
                     textcoords='offset points',
                     ha='left', va='bottom',
                     fontsize=10, color='#333333',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7,
                               edgecolor='none'))  # 加一个半透明白底防止被网格线干扰

        ax1.annotate(f'{shift_center_by_res:.2f} %',
                     xy=(wl_beg+width, shift_center),
                     xytext=(-40, 6),  # 相对中心点向右偏移 6 个像素，向上偏移 6 个像素
                     textcoords='offset points',
                     ha='left', va='bottom',
                     fontsize=10, color='#333333',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7,
                               edgecolor='none'))  # 加一个半透明白底防止被网格线干扰

        # 误差面积填充 (展现带内色散展宽带来的残余误差)
        ax1.fill_between(wl_array, doppler_shift, shift_center, color=color, alpha=0.15)

        # 装饰主轴
        ax1.set_title(f'{name}', pad=10, loc='center')
        ax1.set_xlabel(r'Wavelength $\lambda$ (nm)')
        ax1.set_ylabel(r'Absolute Doppler Shift (nm)')
        ax1.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))

        # 合并图例
        ax1.legend(loc='upper left', framealpha=0.8, fontsize=9)

        # === 绘制次坐标系 (右 Y 轴: 占分辨率百分比 %) ===
        ax2 = ax1.twinx()

        # 获取左轴的 Y 范围，并将其按比例映射为右轴的百分比
        y1_min, y1_max = ax1.get_ylim()
        y2_min = (y1_min / res) * 100
        y2_max = (y1_max / res) * 100
        ax2.set_ylim(y2_min, y2_max)

        ax2.set_ylabel(r'Shift / FWHM (%)', color='#555555')
        ax2.tick_params(axis='y', labelcolor='#555555')
        ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        # 网格与刻度
        ax1.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.5, color='#D5D8DC')
        ax1.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax1.yaxis.set_minor_locator(AutoMinorLocator(5))

    plt.tight_layout(pad=2.0)

    # 导出图片
    if IsSaveFlag:
        save_path = os.path.join(SaveRootPath, '四谱段多普勒频移_7.5km.png')
        plt.savefig(save_path)
        print(f"图表已成功保存至: {save_path}")

    plt.show()


if __name__ == '__main__':
    # 依次调用生成两张图
    # plot_doppler_shift_all_channels()
    # plot_doppler_absolute_error()
    # plot_doppler_relative_error()
    plot_doppler_error_combined()
