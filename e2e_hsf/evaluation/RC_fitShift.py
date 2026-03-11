import pandas as pds
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import matplotlib.pyplot as plt


# ==========================================
#  定义光谱平移函数 (核心算法)
# ==========================================
def apply_shift(wavelen, radiance, shift_val):
    """
    对光谱进行亚像元平移
    :param wavelen: 原始波长网格
    :param radiance: 光谱辐射值
    :param shift_val: 偏移量 (单位同波长)
    :return: 平移后的光谱
    """
    # 建立插值函数 (推荐使用三次样条 cubic，以保证精度)
    # fill_value="extrapolate" 防止波长边缘报错
    f = interp1d(wavelen, radiance, kind='cubic', fill_value="extrapolate")

    # 计算新波长对应的辐射值
    # 如果 shift_val > 0，表示光谱向右平移。
    # 为了在固定网格上得到向右平移的效果，我们需要在 (w - shift) 处采样
    return f(wavelen - shift_val)


# ==========================================
#  定义优化目标函数 (最小化残差)
# ==========================================
def cost_function(x, wavelen, l_nominal, l_target):
    """
    计算当前偏移量下的残差平方和
    """
    current_shift = x[0]

    # 将名义光谱平移，试图去匹配目标光谱(L_shift)
    l_fitted = apply_shift(wavelen, l_nominal, current_shift)

    # 计算残差 (Residual)
    residual = l_target - l_fitted

    # 返回残差平方和 (Cost)
    return np.sum(residual ** 2)


# ==========================================
#  执行配准 (Optimization)
#  Wavelen: 波长数组
#  L_nominal: 未偏移的标称光谱
#  L_shift: 偏移后的光谱
#  True_Shift_Val: 真实波长偏移量
# ==========================================

def spec_fitted(Wavelen, L_nominal, L_shift, True_Shift_Val):
    print("正在进行光谱配准...")

    # 初始猜测偏移量
    x0 = [0.0]

    # 使用 BFGS 或 Nelder-Mead 算法进行优化
    result = minimize(cost_function, x0, args=(Wavelen, L_nominal, L_shift),
                      method='BFGS', tol=1e-8)

    fitted_shift = result.x[0]
    print(f"真实偏移量 (True): {True_Shift_Val:.5f} nm",
          f"最优化偏移量 (Fit):  {fitted_shift:.5f} nm", f"配准误差: {abs(fitted_shift - True_Shift_Val):.5f} nm")

    # ==========================================
    #  计算最终残差并绘图
    # ==========================================

    # 1. 计算未配准直接相减的残差
    residual_raw = L_shift - L_nominal

    # 2. 计算配准后的残差
    L_calibrated = apply_shift(Wavelen, L_nominal, fitted_shift)
    residual_calibrated = L_shift - L_calibrated

    """
    # 绘图展示
    plt.figure(figsize=(10, 8))

    # 子图1: 光谱对比
    plt.subplot(2, 1, 1)
    plt.plot(Wavelen, L_nominal, 'k.-', label='Nominal Model')
    plt.plot(Wavelen, L_shift, 'rv-', alpha=0.7, label='Shifted Observation')
    plt.plot(Wavelen, L_calibrated, 'gx-', linewidth=2, label='Fitted/Calibrated')
    plt.title(f'Spectral Registration (Fitted Shift: {fitted_shift:.4f} nm)')
    plt.legend()
    plt.ylabel('Radiance')
    plt.grid(True)

    # 子图2: 残差对比 (配准后的蓝色残差才是真正会导致XCO2反演误差的'不可消除项')
    plt.subplot(2, 1, 2)
    plt.plot(Wavelen, residual_raw, 'r-', alpha=0.5, label='Raw Residual (No Fit)')
    plt.plot(Wavelen, residual_calibrated, 'b-', linewidth=1.5, label='Final Residual (After Fit)')
    plt.title('Impact of Spectral Shift on Residuals')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Residual (Radiance)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.figure(figsize=(10, 8))
    plt.subplot(2, 1, 1)
    plt.plot(Wavelen, L_nominal/residual_raw, '.')
    plt.title(1/np.average(abs(residual_raw)/L_nominal))
    plt.subplot(2, 1, 2)
    plt.plot(Wavelen, L_nominal/residual_calibrated, '.')
    plt.title(1/np.average(abs(residual_calibrated)/L_nominal))

    plt.show()
    """

    return residual_calibrated


if __name__ == '__main__':
    rootFolder = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\SZA_Albedo_final\Source\XCO424.7911\SZA10_Albedo0.05\Radiance\ILSn_3.14\\'
    Trans_file0 = rootFolder + 'Normal_0.00000\B2_Radiance.csv'

    True_Shift_Val = -0.016
    Trans_file1 = rootFolder + f'WLoffset{True_Shift_Val:.4f}\B2_Radiance.csv'


    Wavelen = pds.read_table(Trans_file0, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[0]
    Trans0 = pds.read_table(Trans_file0, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[5]
    Trans1 = pds.read_table(Trans_file1, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[5]

    spec_fitted(Wavelen, Trans0, Trans1, -True_Shift_Val)
