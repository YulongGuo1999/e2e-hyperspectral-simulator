
Band_Name = ['ABO2', 'WCO2', 'SCO2', 'CH4']
Fig_BandName = ['Band 1', 'Band 2', 'Band 3', 'Band 4']
Band_FullName=['Band 1: O2A-band', 'Band 2: CO2 weak band',
                 'Band 3: CO2 strong band', 'Band 4: CH4 band']
# 光谱维起始波长
Wl_Beg_List = [7.525e+02, 1.59500e+03, 2.04000e+03, 2.27500e+03]
Wl_Beg_Cal_List = [751.52, 1594.79, 2039.57, 2274.90]  # 定标实测值
# 光谱分辨率
FWHM_List = [0.04, 0.07, 0.09, 0.10]
FWHM_Cal_List = [0.0380, 0.0657, 0.0838, 0.0912]  # 定标实测FWHM

# 全谱段宽度
Seg_W_List = [15, 30, 40, 50]
Seg_W_Cal_List = [16.74, 30.67, 40.99, 50.95]  # 定标实测值
# 光谱采样率
N_Sr = 3
N_Sr_Cal = [3.0, 3.0, 3.0, 3.1]  # 定标实测值
# ILS超高斯阶次
ILS_N = 3
ILS_N_Cal = [3.60, 3.14, 3.83, 3.09]  # 定标实测值


# ILS最大偏移波长 [0.2, 0.5, 0.5, 0.5]
Del_Wl_List = [0.2, 0.5, 0.5, 0.5]
# 截取夫郎禾费吸收线附近谱段宽度
# Seg_W_T_List = [0.3, 0.5, 0.8, 0.9]
# ILS、太阳光谱分辨率
Res_List = [0.001, 0.001, 0.001, 0.001]
# 信噪比
SNR_List = [350, 340, 230, 200]
SNR_List_Cal = [357, 343, 241, 205]  # 定标实测值

# 光谱通道间相对辐射定标不确定度
Uncertainty = 0.001
Uncertainty_Cal = [0.0007, 0.0008, 0.0008, 0.0009]  # 定标实测值


