import math
import os.path
import random
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
from scipy.optimize import minimize
import RC_GAS
import RC_define
import RC_math
import RC_profiles
import RC_snr
import RC_weight

# Source:碳源, Sink:碳汇, Neutral:碳中性
CarbonRegion = RC_define.CarbonRegionT
RegionType = RC_define.RegionType
RootPath = RC_define.RootPath

ZGrid = [0, 2, 7, 12, 30, 120]  # 高度网格
Levels = 5  # 高度网格层数
IS_PLOT = True


def LSP(_WFTrans_Gas, _DelTrans, _SNR, _DelRel):
    # 构建系数矩阵（各层权重函数作为列向量）
    M = np.asarray(_WFTrans_Gas[0])
    for v in range(1, Levels):
        M = np.column_stack((M, _WFTrans_Gas[v]))

    # 优化问题的无约束解析解
    Ka = np.linalg.inv(M.T @ M) @ (M.T @ _DelTrans)  # Ka = (M.T @ M)^(-1) @ (M.T @ DelTrans)
    print("无约束解析解：{}".format(Ka))

    # 设置约束条件
    DelRel = abs(_DelRel)
    if RegionType is ('Source' or 'Sink'):  # 碳源、碳汇区域
        delta_map = {
            (3, 4): [0.2, 0.6],  # 0.4*K4<K3<0.8*K4
            (2, 3): [0.4, 0.8],  # 0.3*K3<K2<0.7*K3
        }
        if _DelRel < 0:
            # base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (-DelRel * 2.5, -1e-9),
            #                (-DelRel * 3, -1e-9), (-DelRel * 3, -1e-9)]
            base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (-DelRel * 0.8, DelRel * 0.25),
                           (-DelRel * 3, DelRel * 1), (-DelRel * 3, DelRel * 1)]
        else:
            # base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (1e-9, DelRel * 2.5),
            #                (1e-9, DelRel * 3), (1e-9, DelRel * 3)]
            base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (-DelRel * 0.25, DelRel * 0.8),
                           (-DelRel * 1, DelRel * 3), (-DelRel * 1, DelRel * 3)]
    else:  # 碳中性
        delta_map = {
            (3, 4): [0.5, 1],  # 0.5*K4<K3<K4
            (2, 3): [0.5, 1],  # 0.5*K3<K2<K3
        }
        if _DelRel < 0:
            base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (-DelRel * 2, -1e-9),
                           (-DelRel * 2, -1e-9), (-DelRel * 2, -1e-9)]
        else:
            base_bounds = [(-1e-9, -1e-9), (-DelRel * 0.25, DelRel * 0.25), (1e-9, DelRel * 2),
                           (1e-9, DelRel * 2), (1e-9, DelRel * 2)]
    constraints = []
    if _DelRel < 0:
        for (i, j), d in delta_map.items():
            constraints.extend([
                {'type': 'ineq', 'fun': lambda x, i=i, j=j: d[1] * (-x[j]) - (-x[i])},  # 不等式约束条件 x[i]>d[1]*x[j]
                {'type': 'ineq', 'fun': lambda x, i=i, j=j: (-x[i]) - d[0] * (-x[j])}  # 不等式约束条件 x[i]<d[0]*x[j]
            ])
    else:
        for (i, j), d in delta_map.items():
            constraints.extend([
                {'type': 'ineq', 'fun': lambda x, i=i, j=j: d[1] * x[j] - x[i]},  # 不等式约束条件 x[i]<d[1]*x[j]
                {'type': 'ineq', 'fun': lambda x, i=i, j=j: x[i] - d[0] * x[j]}  # 不等式约束条件 x[i]>d[0]*x[j]
            ])

    # 设置优化参数
    initial_guess = np.array([_DelRel for i in range(Levels)])  # 初始猜测值设置为整体CO2浓度变化比例均值
    bounds = [base_bounds[i] for i in range(Levels)]  # 基础边界约束

    # 构建优化问题
    lambda_val = np.std(_SNR) / np.mean(_SNR)  # 正则化系数, 越接近于0则可能会过拟合噪声(低SNR区域, 即CO2吸收峰区域)
    # lambda_val = 0    # 验证模型精度时设置为0
    print("正则化系数：%f" % lambda_val)

    # 目标函数 f(K) = 0.5||MK - DelTrans||² + 0.5λ||K||²
    def objective(K):
        # Peak_id = np.asarray([144, 154, 163, 174, 184, 195, 207, 218, 230, 243, 255, 268, 282, 295,
        #                       309, 323, 338, 353, 368, 384, 400, 416, 432, 449, 475, 493, 511, 529,
        #                       547, 567, 586, 605, 625, 646, 666, 687, 708, 729, 751, 774, 796, 819,
        #                       843, 866, 890, 914, 939])
        _residual = M @ K - _DelTrans
        # data_term = 0.5 * np.sum(_residual[Peak_id] ** 2)  # 数据项: 0.5||Mx - Y_SNR||²
        data_term = 0.5 * np.sum(_residual ** 2)  # 数据项: 0.5||Mx - Y_SNR||²
        reg_term = 0.5 * lambda_val * np.sum(K ** 2)  # 正则化项: 0.5λ||x||²
        return data_term + reg_term

    # 目标函数的梯度
    def gradient(K):
        _residual = M @ K - _DelTrans
        grad_data = M.T @ _residual  # 数据项梯度: M^T (MK - _DelTrans)
        grad_reg = lambda_val * K  # 正则化项梯度: λK
        return grad_data + grad_reg

    # W = np.diag((_SNR ** 2)/max(_SNR**2))   # 归一化信噪比权重矩阵
    # # 定义目标函数 (若增加信噪比权重, 则会进一步降低CO2吸收线部分(低SNR部分)的拟合优度)
    # def objective(K):
    #     _residual = M @ K - _DelTrans
    #     return 0.5 * _residual.T @ W @ _residual
    # # 定义目标函数的梯度
    # def gradient(K):
    #     _residual = M @ K - _DelTrans
    #     return M.T @ W @ _residual

    # 执行优化
    result = minimize(
        objective,
        initial_guess,
        method='SLSQP',
        jac=gradient,
        bounds=bounds,
        constraints=constraints,
        options={
            'maxiter': 9999}
    )

    # 结果处理与验证
    if result.success:
        optimal_K = result.x
        nit = result.nit  # 执行迭代次数
        fun = result.fun  # 目标函数在最优点的值
        synthetic = M @ result.x
        residual = np.linalg.norm(M @ optimal_K - _DelTrans)  # 约 residual<0.007时, 可认为拟合成功
        print("优化成功: 迭代次数 {}, 目标函数最优值{}".format(nit, fun))
        print(f"残差范数: {residual:.6f}")
        print("系数结果：")
        for idx, k in enumerate(optimal_K):
            print(f"K{idx + 1}: {k:.6f}")
        return [optimal_K, synthetic, nit, fun, residual, lambda_val]
    else:
        print("优化失败:", result.message)


class XCO2:
    def __init__(self, _DelTrans, _SNR, _NP_Flag=None):
        self.SNR = _SNR
        self.NP_Flag = _NP_Flag
        # self.WF_FilePath = RootPath + '{}\\XCO{}\\' \
        #     .format(RegionType, CarbonRegion[RegionType]['TXCO2'])
        self.WF_FilePath = RootPath + 'XCO{}\\SZA{}_Albedo{}' \
            .format(CarbonRegion[RegionType]['TXCO2'], int(RC_define.SZA / RC_define.PI * 180), RC_define.Albedo)
        self.DelTrans = _DelTrans  # 输入透过率残差谱

        self.ObjWF = RC_weight.Weight(self.WF_FilePath, Levels)
        self.ObjGAS = RC_GAS.GAS2(self.WF_FilePath, True)
        df_irrad = self.ObjGAS.ILS_Conv('B2', self.ObjGAS.get_BandIrrad()['B2'], 'WAVELEN', 'IRRAD')
        self.wlGAS = df_irrad['WAVELEN']
        self.irradGAS = df_irrad['IRRAD']  # ILS卷积后太阳光谱辐照度

        # ILS卷积后各层透过率权重计算
        self.WFTrans_Gas = []
        for v in range(Levels):
            df_wf = self.ObjGAS.ILS_Conv('B2', self.ObjWF._BandWF['B2']['co2'][v], 'WAVELEN', 'WF')
            self.WFTrans_Gas.append(df_wf['WF'] / (self.irradGAS / math.pi * math.cos(RC_define.SZA) * RC_define.Albedo))

        # 总透过率权重&&整体比例系数计算
        self.WFTransSum = self.ObjGAS.ILS_Conv('B2', self.ObjWF._BandWFSum['B2']['co2'], 'WAVELEN', 'WF')['WF'] \
                          / (self.irradGAS / math.pi * math.cos(RC_define.SZA) * RC_define.Albedo)
        self.DelRelSum = np.sum(self.DelTrans) / np.sum(self.WFTransSum)
        print("整体比例系数：{}".format(self.DelRelSum))

        if not os.path.exists(RootPath + 'Result'):
            os.mkdir(RootPath + 'Result')
        self.result_path = RootPath + 'Result\\'

        # 对于输入透过率变化量曲线，考虑分别计算正向影响与负向影响，最终影响以±XCO2的形式表述
        if self.NP_Flag is True:
            self.P_id = []  # 正向影响元素id
            self.N_id = []  # 负向影响元素id
            for idx in range(len(self.DelTrans)):
                if self.DelTrans[idx] * self.WFTrans_Gas[-1][idx] >= 0:
                    self.P_id.append(idx)
                else:
                    self.N_id.append(idx)
            self.WFTrans_Gas_Pos = []  # 正向影响部分权重函数
            self.WFTrans_Gas_Neg = []  # 负向影响部分权重函数
            for v in range(0, Levels):
                self.WFTrans_Gas_Pos.append(self.WFTrans_Gas[v][self.P_id])
                self.WFTrans_Gas_Neg.append(self.WFTrans_Gas[v][self.N_id])
            self.DelTrans_Pos = self.DelTrans[self.P_id]  # 正向影响部分透过率残差谱
            self.DelTrans_Neg = self.DelTrans[self.N_id]  # 负向影响部分透过率残差谱
            self.DelRel_P = np.sum(self.DelTrans[self.P_id]) / np.sum(self.WFTransSum.values[self.P_id])
            self.DelRel_N = np.sum(self.DelTrans[self.N_id]) / np.sum(self.WFTransSum.values[self.N_id])
            print("正向整体比例系数：{}\n负向整体比例系数：{}".format(self.DelRel_P, self.DelRel_N))

    def DelXCO2(self):
        if IS_PLOT:
            fig, ax = plt.subplots(2, 1, figsize=[10, 8])
            fig.suptitle("总透过率权重 && 透过率变化量\n总比例系数：{}".format(self.DelRelSum), fontproperties="SimHei")
            ax[0].set_title('总透过率权重', fontproperties="SimHei")
            ax[0].plot(self.wlGAS, self.WFTransSum, '.-', linewidth=0.5, markersize=4)
            ax[1].set_title('透过率变化量', fontproperties="SimHei")
            ax[1].plot(self.wlGAS, self.DelTrans, '.-', linewidth=0.5, markersize=4)
            plt.savefig(main_ESNR_FilePath + 'WFTransSum_DelRel.png')

            plt.figure(figsize=[8, 4])
            plt.title("WFTrans")
            for v in range(Levels):
                plt.plot(self.wlGAS, self.WFTrans_Gas[v], '.-', linewidth=0.5, markersize=2,
                         label="{}km".format(ZGrid[Levels - v - 1]))
            plt.legend()
            plt.savefig(main_ESNR_FilePath + 'WFTrans.png'.format(RegionType))
            plt.close('all')

        if self.NP_Flag is True:
            LSP_Coef_P = LSP(self.WFTrans_Gas_Pos, self.DelTrans_Pos, self.SNR, self.DelRel_P)
            LSP_Coef_N = LSP(self.WFTrans_Gas_Neg, self.DelTrans_Neg, self.SNR, self.DelRel_N)
            if IS_PLOT:
                plt.figure(figsize=[12, 4])
                plt.subplot(121)
                plt.plot(self.wlGAS, self.DelTrans, 'y.', linewidth=0.5, markersize=4, label="DelTrans")
                plt.plot(self.wlGAS[self.P_id], self.DelTrans_Pos, 'r-', linewidth=0.5, markersize=4,
                         label="DelTrans_Pos")
                plt.plot(self.wlGAS[self.P_id], LSP_Coef_P[1], 'b-', linewidth=0.5, markersize=4, label="synthetic_Pos")
                plt.legend()
                plt.subplot(122)
                plt.plot(self.wlGAS, self.DelTrans, 'y.', linewidth=0.5, markersize=4, label="DelTrans")
                plt.plot(self.wlGAS[self.N_id], self.DelTrans_Neg, 'r-', linewidth=0.5, markersize=4,
                         label="DelTrans_Neg")
                plt.plot(self.wlGAS[self.N_id], LSP_Coef_N[1], 'b-', linewidth=0.5, markersize=4, label="synthetic_Neg")
                plt.legend()
                # plt.savefig(self.result_path + 'DelTrans.png'.format(RegionType))
                plt.show()
            return LSP_Coef_P, LSP_Coef_N

        else:
            LSP_Coef = LSP(self.WFTrans_Gas, self.DelTrans, self.SNR, self.DelRelSum)
            if IS_PLOT:
                plt.figure(figsize=[12, 4])
                plt.plot(self.wlGAS, self.DelTrans, 'y.-', linewidth=0.5, markersize=4, label="DelTrans")
                plt.plot(self.wlGAS, LSP_Coef[1], 'b.-', linewidth=0.5, markersize=4, label="synthetic")
                plt.legend()
                plt.savefig(main_ESNR_FilePath + 'synthetic_30.png')
                plt.close('all')
                # plt.show()
            return LSP_Coef


# 评价不同量级XCO2, 检测模型精度
def accuracy_verify(_TransFP_Prior, _TransFP_True, _SNRFilename, CO2Grid_True):
    TransFP_Prior = _TransFP_Prior
    TransGas_Prior = pds.read_table(TransFP_Prior, sep=',', skiprows=0, header=0).values.transpose()[5]
    TransFP_True = _TransFP_True
    TransGas_True = pds.read_table(TransFP_True, sep=',', skiprows=0, header=0).values.transpose()[5]
    m_DelTrans = TransGas_True - TransGas_Prior  # 透过率残差谱

    SNR = pds.read_table(_SNRFilename, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[1]
    # 优化比例系数计算
    # plt.figure()
    # plt.plot(TransGas_Prior - TransGas_True, 'y.-', linewidth=0.5, markersize=3)
    # # plt.plot(m_DelTrans,'b.-', linewidth=0.5,markersize=3)
    # # plt.plot(np.asarray(m_DelTrans)/np.asarray(TransGas_Prior)*100)
    # plt.show()
    XCO2_obj = XCO2(m_DelTrans, SNR)
    m_LSP_Coef = XCO2_obj.DelXCO2()
    m_Coef = m_LSP_Coef[0][::-1]

    # CO2廓线、XCO2值先验值
    ProfileFP = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\\USER_PROFILES\RC\\usstandard\\'
    Pro_obj = RC_profiles.ProFile(ProfileFP + 'usstandard.dat')
    zkm_id = [RC_math.find_closest(Pro_obj.m_PROFILE['Altitude[km]'], zkm) for zkm in ZGrid]
    Pro_obj.userdef_co2(ZGrid, CarbonRegion[RegionType]['TCO2Grid'])
    XCO2_Prior = Pro_obj.xco2_cal()
    if IS_PLOT:
        plt.figure(figsize=[8, 5])
        plt.title('CO2_VMR[ppm]')
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'][zkm_id], Pro_obj.m_PROFILE['Altitude[km]'][zkm_id], 'yx',
                 markersize=8)
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'], Pro_obj.m_PROFILE['Altitude[km]'], 'y.-', linewidth=0.5,
                 markersize=4,
                 label="Prior")
    # CO2廓线、XCO2值真实值
    Pro_obj.userdef_co2(ZGrid, CO2Grid_True)
    XCO2_True = Pro_obj.xco2_cal()
    if IS_PLOT:
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'][zkm_id], Pro_obj.m_PROFILE['Altitude[km]'][zkm_id], 'bx',
                 markersize=8)
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'], Pro_obj.m_PROFILE['Altitude[km]'], 'b.-', linewidth=0.5,
                 markersize=4,
                 label="True")
    # CO2廓线、XCO2值拟合优化值
    CO2Grid_Ret = np.asarray(CarbonRegion[RegionType]['TCO2Grid']) * (1 + np.append(m_Coef, 0))
    Pro_obj.userdef_co2(ZGrid, CO2Grid_Ret)
    XCO2_Ret = Pro_obj.xco2_cal()
    if IS_PLOT:
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'][zkm_id], Pro_obj.m_PROFILE['Altitude[km]'][zkm_id], 'rx',
                 markersize=8)
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'], Pro_obj.m_PROFILE['Altitude[km]'], 'r.-', linewidth=0.5,
                 markersize=4,
                 label="Ret")
        plt.legend()
        plt.title(
            "先验XCO2：{:.4f}, 真实XCO2: {:.4f}, 最优化值: {:.4f}\n真实XCO2变化量：{:.4f},最优化XCO2变化量：{:.4f}".format(
                XCO2_Prior, XCO2_True, XCO2_Ret, XCO2_True - XCO2_Prior, XCO2_Ret - XCO2_Prior),
            fontproperties="SimHei")
        plt.savefig(main_XCO2_FilePath + 'CO2Grid_{:.4f}_{:.4f}.png'.format(XCO2_Prior, XCO2_True))
        plt.close('all')
        # plt.show()

    print("真实值: {}, 最优化值: {}, 最优化XCO2变化量：{}".format(XCO2_True, XCO2_Ret, XCO2_Ret - XCO2_True))
    result_text = ['ZGrid:' + str(ZGrid),
                   'TransFP_Prior:' + TransFP_Prior, 'TransFP_True:' + TransFP_True + '\n',
                   'TCO2Grid:' + str(CarbonRegion[RegionType]['TCO2Grid']), 'XCO2_Prior:' + str(XCO2_Prior) + '\n',
                   'CO2Grid_True:' + str(CO2Grid_True), 'XCO2_True:' + str(XCO2_True) + '\n',
                   'XCO2_True:' + str(XCO2_True), 'XCO2_Ret:' + str(XCO2_Ret) + '\n',
                   'Error:' + str(XCO2_Ret - XCO2_True) + '\n',
                   'Ret_Coef:' + str(m_Coef), 'nit:' + str(m_LSP_Coef[2]),
                   'fun:' + str(m_LSP_Coef[3]), 'residual:' + str(m_LSP_Coef[4])]
    with open(main_XCO2_FilePath + 'XCO2_{:.4f}_{:.4f}.csv'.format(XCO2_Prior, XCO2_True),
              'w') as f:
        for text in result_text:
            f.write(text + '\n')


# 评价信噪比&&通道间相对辐射定标不确定度影响(可针对不同太阳高度角、地表反照率、采用SNR计算各情况下真实值)
# 绘制太阳天顶角&地表反照率——XCO2误差曲线(分析在标称信噪比水平SZA=60，Albedo=0.05&&SNR=340水平下，各SZA、Albedo对XCO2误差影响)
def ESNR_XCO2(_TransFP_Prior, _TransFP_BG, ESNR_fp, _AbsorbLines, Is_SNR=False):
    # 透过率曲线
    TransFP_Prior = _TransFP_Prior
    Trans_Prior = pds.read_table(TransFP_Prior, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[5]
    # 信噪比曲线
    SNRFilename = ESNR_fp
    AbsorbLines = _AbsorbLines
    if not Is_SNR:
        SNR = pds.read_table(SNRFilename, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[1]
        ESNR = pds.read_table(SNRFilename, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[2]
        SNRTotal = pds.read_table(SNRFilename, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[3]
        SNRTotal_equ = SNRTotal * math.sqrt(AbsorbLines)
    else:
        # 无 ESNR影响
        SNR = pds.read_table(SNRFilename, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[1]
        SNRTotal_equ = SNR * math.sqrt(AbsorbLines)

    # # 各透过率曲线需减去 XCO2=0时的透过率曲线, 以去除H2O、温度等对透过率曲线的影响, 从而使透过率曲线仅保留CO2影响部分
    TransFP_BG = _TransFP_BG
    Trans_BG = pds.read_table(TransFP_BG, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[5]

    Del_Trans = (Trans_Prior - Trans_BG) / SNRTotal_equ

    DelTrans_rel = np.average(Del_Trans / (Trans_Prior - Trans_BG))
    DelTrans_rel_XCO2 = np.average(Del_Trans / (Trans_Prior - Trans_BG)) / 0.0011
    print("平均透过率相对变化量>>>{}\n等同XCO2 (1ppm=0.0011)>>{}".format(DelTrans_rel, DelTrans_rel_XCO2))

    # plt.figure(figsize=[7,5])
    # plt.plot(Trans_Prior - Trans_BG, linewidth=0.5, label='SNRTotal_equ')
    # plt.figure(figsize=[7, 5])
    # plt.plot((Trans_Prior - Trans_BG) / np.mean(SNRTotal_equ), linewidth=0.5, label='SNR_equ')
    # # plt.figure(figsize=[7, 5])
    # plt.plot(Del_Trans, linewidth=0.5, label='SNR_equ')
    # plt.legend()
    # plt.show()

    # TransFP_BG = _TransFP_True
    # Trans_BG = pds.read_table(TransFP_BG, sep=',', skiprows=0, header=0, encoding='utf-8').values.transpose()[5]
    # # 优化比例系数计算
    # # Del_Trans = Trans_BG*(1+1/SNRTotal_equ) - Trans_Prior   # 计算信噪比对优化最大影响(正向影响)
    # Del_Trans = Trans_BG - Trans_Prior        # 验证优化模型精度

    xco2_obj = XCO2(Del_Trans, SNRTotal_equ)
    m_LSP_Coef = xco2_obj.DelXCO2()
    m_Coef = m_LSP_Coef[0][::-1]

    # CO2廓线、XCO2值先验值
    ProfileFP = r'D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_BASES\\USER_PROFILES\RC\\usstandard\\'
    Pro_obj = RC_profiles.ProFile(ProfileFP + 'usstandard.dat')
    zkm_id = [RC_math.find_closest(Pro_obj.m_PROFILE['Altitude[km]'], zkm) for zkm in ZGrid]
    Pro_obj.userdef_co2(ZGrid, CarbonRegion[RegionType]['TCO2Grid'])
    XCO2_Prior = Pro_obj.xco2_cal()
    if IS_PLOT:
        plt.figure(figsize=[8, 5])
        plt.title('CO2_VMR[ppm]')
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'][zkm_id], Pro_obj.m_PROFILE['Altitude[km]'][zkm_id], 'yx',
                 markersize=8)
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'], Pro_obj.m_PROFILE['Altitude[km]'], 'y.-', linewidth=0.5,
                 markersize=4, label="Prior")

    # CO2廓线、XCO2值拟合优化值
    CO2Grid_Ret = np.asarray(CarbonRegion[RegionType]['TCO2Grid']) * (1 + np.append(m_Coef, 0))
    Pro_obj.userdef_co2(ZGrid, CO2Grid_Ret)
    XCO2_Ret = Pro_obj.xco2_cal()
    if IS_PLOT:
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'][zkm_id], Pro_obj.m_PROFILE['Altitude[km]'][zkm_id], 'rx',
                 markersize=8)
        plt.plot(Pro_obj.m_PROFILE['CO2_VMR[ppm]'], Pro_obj.m_PROFILE['Altitude[km]'], 'r.-', linewidth=0.5,
                 markersize=4,
                 label="Ret")
        plt.legend()
        plt.title("先验XCO2：{}\n最优化值: {}, 最优化XCO2变化量：{}".format(XCO2_Prior, XCO2_Ret, XCO2_Ret - XCO2_Prior)
                  , fontproperties="SimHei")
        plt.savefig(main_ESNR_FilePath + 'CO2Grid_Prior&&Ret_{}.png'.format(_AbsorbLines))
        # plt.show()
        plt.close('all')

    print('ESNR_FilePath:{}'.format(main_ESNR_FilePath))
    print("先验XCO2：{}".format(XCO2_Prior))
    print("最优化值: {}, 最优化XCO2变化量：{}\n\n".format(XCO2_Ret, XCO2_Ret - XCO2_Prior))

    result_text = ['ZGrid:' + str(ZGrid),
                   'TransFP_Prior:' + TransFP_Prior, 'TransFP_BG:' + TransFP_BG, 'SNRFilename:' + SNRFilename + '\n',
                   'AbsorbLines:' + str(AbsorbLines) + '\n',
                   'TCO2Grid:' + str(CarbonRegion[RegionType]['TCO2Grid']), 'XCO2_Prior:' + str(XCO2_Prior) + '\n',
                   'CO2Grid_Ret:' + str(CO2Grid_Ret), 'XCO2_Ret:' + str(XCO2_Ret) + '\n',
                   'XCO2_Error:' + str(XCO2_Ret - XCO2_Prior) + '\n',
                   'Ret_Coef:' + str(m_Coef), 'nit:' + str(m_LSP_Coef[2]), 'fun:' + str(m_LSP_Coef[3]),
                   'residual:' + str(m_LSP_Coef[4]), 'lambda_val:' + str(m_LSP_Coef[5]) + '\n',
                   'DelTrans_rel:' + str(DelTrans_rel), 'DelTrans_rel_XCO2(/0.0011):' + str(DelTrans_rel_XCO2)]

    with open(main_ESNR_FilePath + 'LSP_Result_{}.csv'.format(_AbsorbLines), 'w') as f:
        for text in result_text:
            f.write(text + '\n')
    f.close()


if __name__ == '__main__':
    m_offset_type = -1

    SZA_l = [60]
    Albedo_l = [0.05]
    for m_SZA in SZA_l:
        for m_Albedo in Albedo_l:
            RC_define.SZA = m_SZA / 180 * RC_define.PI
            RC_define.Albedo = m_Albedo
            SZA_t = int(RC_define.SZA / RC_define.PI * 180)  # SZA string
            SZA_v = RC_define.SZA
            Albedo_t = RC_define.Albedo

            m_TransFP_Prior = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Resoffset0.002\\B2_Radiance.csv'.format(
                CarbonRegion[RegionType]['TXCO2'], m_SZA, m_Albedo)
            # # 420.6322 428.9500
            XCO2_True = '428.9500'
            m_TransFP_True = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'.format(
                XCO2_True, m_SZA, m_Albedo)
            m_SNR_FilePath = RootPath + 'XCO{}\\SZA{}_Albedo{}\\SNR\\ILSn_3.14\\B2_SNR.csv'.format(XCO2_True, m_SZA, m_Albedo)
            main_XCO2_FilePath = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Normal_0.00000\\'.format(
                XCO2_True, m_SZA, m_Albedo)
            main_ESNR_FilePath = main_XCO2_FilePath
            RC_define.m_ResOffset = 0.002
            accuracy_verify(m_TransFP_Prior, m_TransFP_True, m_SNR_FilePath, np.asarray([444, 436, 426, 421.5, 408, 408]))

    # m_offset_type = float(sys.argv[1])
    # m_offset_type = 5
    SZA_l = [10, 20, 30, 40, 50, 60, 70, 80]
    Albedo_l = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for m_SZA in SZA_l:
        for m_Albedo in Albedo_l:
            RC_define.SZA = m_SZA / 180 * RC_define.PI
            RC_define.Albedo = m_Albedo
            SZA_t = int(RC_define.SZA / RC_define.PI * 180)  # SZA string
            SZA_v = RC_define.SZA
            Albedo_t = RC_define.Albedo

            RootPath_t = RootPath + '\XCO{}\\SZA{}_Albedo{}\\'.format(CarbonRegion[RegionType]['TXCO2'], m_SZA,
                                                                      m_Albedo)
            m_TransFP_Prior = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'.format(
                CarbonRegion[RegionType]['TXCO2'], m_SZA, m_Albedo)
            m_TransFP_BG = RootPath + 'XCO0.0000\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Normal_0.00000\\B2_Radiance.csv'.format(
                m_SZA, m_Albedo)

            # SNR
            main_ESNR_FilePath = RootPath_t + 'SNR\\ILSn_3.14\\'
            if not os.path.exists(main_ESNR_FilePath + 'LSP_Result_1.csv'):
                ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_SNR.csv', 1, True)

            # 暗背景系统偏移
            if m_offset_type == 0:
                # DarkOffset_level = [0.000 + 0.001 * i for i in np.arange(-10, 11)]
                DarkOffset_level = [0.000 + 0.001 * i for i in np.arange(-10, 11)]
                for darkoff in DarkOffset_level:
                    main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\DarkDNOffset{:.3f}\\'.format(
                        darkoff)
                    # if os.path.exists(main_ESNR_FilePath + 'LSP_Result.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 非线性校正误差
            elif m_offset_type == 1:
                Gain2 = [0.1 * i/2 for i in np.arange(-10, 11, 1)]
                for gain2 in Gain2:
                    main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\Nonlinear{:.2f}E-11\\'.format(
                        gain2)
                    # if os.path.exists(main_ESNR_FilePath + 'LSP_Result.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 辐射定标偏置误差
            elif m_offset_type == 2:
                # Offset_OffsetLevel = [0.00 + 0.05 * i for i in np.arange(-10, 11)]
                # Offset_OffsetLevel = [0.00 + 0.1 * i for i in np.arange(-5, 6)]
                Offset_OffsetLevel = [0.00 + 0.1 * i for i in np.arange(-8, 9, 1)]
                for offset in Offset_OffsetLevel:
                    main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\OffsetOffset{:.3f}\\'.format(
                        offset)
                    # if os.path.exists(main_ESNR_FilePath+'LSP_Result.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 辐射定标增益误差
            elif m_offset_type == 3:
                Gain1_OffsetLevel = [0.000 + 0.005 * i for i in np.arange(-14, 16, 2)]
                for gain1off in Gain1_OffsetLevel:
                    main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\Gain1Offset{:.3f}\\'.format(
                        gain1off)
                    if os.path.exists(main_ESNR_FilePath + 'LSP_Result.csv'):
                        continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # ILS超高斯阶次误差
            elif m_offset_type == 4:
                ILSn = [3.14 + 0.04 * i for i in np.arange(-10, 11)]
                for ilsn in ILSn:
                    if ilsn == 3.14:
                        continue
                    main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_{:.2f}\\Normal_0.00000\\'.format(ilsn)
                    if os.path.exists(main_ESNR_FilePath+'LSP_Result_1.csv'):
                        continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # ILS不规则误差
            elif m_offset_type == 5:
                path = os.walk(RootPath_t + 'Radiance\\ILSn_3.14')
                DiffIndex = []
                for path_lst, dir_lst, file_lst in path:
                    for dir_name in dir_lst:
                        if dir_name.split('_')[0] == 'BottomBulge':  # BottomBulge,TopDepress
                            DiffIndex.append(float(dir_name.split('_')[1]))
                for diffindex in DiffIndex:
                    main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\BottomBulge_{:.5f}\\'.format(
                        diffindex)
                    if os.path.exists(main_ESNR_FilePath + 'LSP_Result_1.csv'):
                        continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            elif m_offset_type == 6:
                path = os.walk(RootPath_t + 'Radiance\\ILSn_3.14')
                DiffIndex = []
                for path_lst, dir_lst, file_lst in path:
                    for dir_name in dir_lst:
                        if dir_name.split('_')[0] == 'TopDepress':  # BottomBulge,TopDepress
                            DiffIndex.append(float(dir_name.split('_')[1]))
                for diffindex in DiffIndex:
                    main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\TopDepress_{:.5f}\\'.format(
                        diffindex)
                    # if os.path.exists(main_ESNR_FilePath + 'LSP_Result.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 通道间相对辐射定标误差
            elif m_offset_type == 7:
                RelCal_OffsetLevel = [0.000 + 0.0002 * i for i in np.arange(1, 16)]
                for relcaloff in RelCal_OffsetLevel:
                    main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_3.14\\RelCal{:.4f}\\'.format(
                        relcaloff)
                    # if os.path.exists(main_ESNR_FilePath + 'LSP_Result_1.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 波长偏移
            elif m_offset_type == 8:
                WLOffset = [0.002 * i for i in np.arange(-8, 9)]
                for wl_offset in WLOffset:
                    if wl_offset == 0:
                        continue
                    main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\WLOffset{:.4f}\\'.format(wl_offset)
                    # if os.path.exists(main_ESNR_FilePath+'LSP_Result_1.csv'):
                    #     continue
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR.csv', 1)

            # 光谱分辨率展宽
            elif m_offset_type == 9:
                ResOffset = [0.001 * i for i in np.arange(-5, 16)]
                for res_offset in ResOffset:
                    if res_offset == 0:
                        continue
                    # 对于光谱分辨率展宽,直接利用SNR*[先验CO2吸收廓线(res_offset)-背景廓线(res_offset)]形式计算残差谱线
                    m_TransFP_Prior = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Resoffset{:.3f}\\B2_Radiance.csv'.format(
                        CarbonRegion[RegionType]['TXCO2'], m_SZA, m_Albedo, res_offset)
                    m_TransFP_BG = RootPath + 'XCO0.0000\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Resoffset{:.3f}\\B2_Radiance.csv'.format(
                        m_SZA, m_Albedo, res_offset)
                    main_ESNR_FilePath = RootPath + 'XCO{}\\SZA{}_Albedo{}\\Radiance\\ILSn_3.14\\Resoffset{:.3f}\\'.format(
                        CarbonRegion[RegionType]['TXCO2'], m_SZA, m_Albedo, res_offset)
                    RC_define.m_ResOffset = res_offset
                    # main_ESNR_FilePath = RootPath_t + 'Radiance\\ILSn_3.14\\ResOffset{:.3f}\\'.format(res_offset)
                    ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, RootPath_t + f'\\SNR\\ILSn_3.14\\' + 'B2_SNR.csv', 1, True)

            # 各辐射定标源综合误差
            elif m_offset_type == 10:
                Gain1Offset_level = RC_define.Sync_Gain1Offset_level  # 绝对辐射定标精度
                Offset_OffsetLevel = RC_define.Sync_Offset_OffsetLevel  # 正向影响CorRad
                DarkOffset_level = RC_define.Sync_DarkOffset_level  # 正向影响CorRad
                Gain2 = RC_define.Sync_Gain2  # 负向影响CorRad
                RelCal_OffsetLevel = RC_define.Sync_RelCal_OffsetLevel  # 通道间相对辐射定标精度

                main_ESNR_FilePath = RootPath_t + 'CorRadiance\\ILSn_2.50\\All_{:.3f}_{:.3f}_{:.2f}E-11_{:.3f}_{:.4f}\\'. \
                    format(Gain1Offset_level, Offset_OffsetLevel, Gain2 * 1e11, DarkOffset_level, RelCal_OffsetLevel)
                # if os.path.exists(main_ESNR_FilePath + 'LSP_Result.csv'):
                #     continue
                ESNR_XCO2(m_TransFP_Prior, m_TransFP_BG, main_ESNR_FilePath + 'B2_ESNR_2.csv', 1)

