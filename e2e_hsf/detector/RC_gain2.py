import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate


def calculate_INLE(DN, Rad_linear, Rad_nonlinear):
    """
    计算整体非线性度误差 (Integrated Nonlinearity Error)

    参数:
    DN -- 输入数字信号列表/数组 (n维)
    Rad_linear -- 线性模型输出的辐射值列表/数组 (n维)
    Rad_nonlinear -- 非线性模型输出的辐射值列表/数组 (n维)

    返回:
    INLE -- 整体非线性度误差 (标量)
    """
    # 转换为NumPy数组确保计算效率
    DN = np.asarray(DN)
    Rad_linear = np.asarray(Rad_linear)
    Rad_nonlinear = np.asarray(Rad_nonlinear)

    # 计算相对误差函数 (NLI)
    with np.errstate(divide='ignore', invalid='ignore'):
        # 避免除零错误：在分母接近零时使用安全除法
        rel_error = np.abs((Rad_nonlinear - Rad_linear) / Rad_linear)
        # 处理Rad_linear为零的情况
        zero_mask = np.isclose(Rad_linear, 0, atol=1e-12)
        rel_error[zero_mask] = np.abs(Rad_nonlinear[zero_mask])

    # 使用梯形法则进行数值积分
    integral = integrate.trapezoid(rel_error, DN)

    # 计算动态范围
    DN_range = DN.max() - DN.min()

    # 计算INLE
    INLE = (1 / DN_range) * integral if DN_range > 0 else 0

    return INLE


def Gain2_to_INLE(_gain2):
    dy_max = 60.67 / 1e3
    dy_min = 0.007 / 1e3
    BitNum = 2 ** 14
    DarkDN = 2000
    gain1 = (dy_max - dy_min) / (BitNum - DarkDN)
    offset = dy_min
    gain2 = _gain2
    # 创建DN值
    DN = np.linspace(DarkDN, BitNum, 20)

    # 线性模型辐射值
    Rad_linear = gain1 * DN + offset

    # 非线性模型辐射值 (添加二次项)
    Rad_nonlinear = gain2 * (DN - DarkDN) * (DN - (BitNum - DarkDN)) + gain1 * DN + offset
    # Rad_nonlinear = gain2 * DN**2 + gain1 * DN + offset

    INL_value = np.max(np.abs(Rad_nonlinear-Rad_linear))/(dy_max-dy_min)

    # 计算INLE
    inle_value = calculate_INLE(DN, Rad_linear, Rad_nonlinear)

    # print("max L:{}".format(np.max(np.abs(Rad_nonlinear-Rad_linear))))
    # print("INL:{}%".format(INL_value))
    # # 结果展示 (转换为百分比)
    # print(f"整体非线性度误差(INLE): {inle_value:.4f} ({inle_value * 100:.2f}%)")
    #
    # plt.figure(figsize=(10, 6))
    # plt.plot(DN, Rad_linear, 'b-', label='Linear Model')
    # plt.plot(DN, Rad_nonlinear, 'r--', label='Nonlinear Model')
    # plt.fill_between(DN, Rad_linear, Rad_nonlinear,
    #                  where=(Rad_nonlinear > Rad_linear),
    #                  facecolor='red', alpha=0.3,
    #                  label='Nonlinearity Area')
    # plt.title(f"Radiation Correction Models (INLE = {inle_value * 100:.2f}%)")
    # plt.xlabel('Digital Number (DN)')
    # plt.ylabel('Radiance (W/m²/sr)')
    # plt.legend()
    # plt.grid(True)
    # # plt.savefig('radiation_correction_inle.png', dpi=150)
    # plt.show()

    return [INL_value,inle_value]


if __name__ == "__main__":
    Gain2_to_INLE(-0.15e-9)