import h5py
import tifffile
from matplotlib.pyplot import figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds

def SpecCal():
    """
    # 打开 H5 文件
    file_path = r"D:\SC_PY\Spec_calibration_v2.0\CalData\SpeCal\ILS\B4\\"
    file_name = "ILS_result_all_final.h5"
    with h5py.File(file_path + file_name, 'r') as f:
        print("文件中的对象：")
        for name in f:
            print(name) # 输出顶层对象名称

        # 遍历并查看数据集内容
        for dataset_name in f.keys():
            dataset = f[dataset_name]
            print(f"数据集名称: {dataset_name}, 数据形状: {dataset.shape}")

            v_name = ["falg", "a", "x0", "sigma", "offset", "r_squared", "sigma", "err", "FWHM", "W", "ILS_cal_ac", "K"]
            for i in range(len(v_name)):
                df = pds.DataFrame(dataset[i,:,:])
                df.to_csv(file_path + "B4_" + v_name[i] + ".csv", index=False)
    """
    m_Band = 3
    file_path = "D:\SC_PY\Spec_calibration_v2.0\CalData\SpeCal\ILS\B{0}\\".format(m_Band)
    file_name = "B{0}_x0".format(m_Band)
    flag_filename = "B{0}_falg".format(m_Band)
    df_flag = pds.read_csv(file_path + flag_filename +'.csv').values
    df = pds.read_csv(file_path + file_name +'.csv').values

    non_zero_df = df[df != 0]

    # print(np.max(non_zero_df), np.min(non_zero_df))
    # print(np.mean(non_zero_df),np.std(non_zero_df),np.mean(non_zero_df)+3*np.std(non_zero_df))

    df_min = []
    df_max = []
    df_mean = []
    plt.figure()
    for i in range(len(df)):
        non_df = df[i][df_flag[i]==1]
        # non_df = non_df[(np.mean(non_df)-3*np.std(non_df)<non_df) & (non_df<np.mean(non_df)+3*np.std(non_df))]  
        plt.plot(non_df,'-',lw=0.2)
        df_max.append(np.max(non_df))
        df_min.append(np.min(non_df))
        df_mean.append(np.mean(non_df))
        print(np.mean(non_df))
    # plt.title("B{}: FWHM(Non_Zero and ±3sd)\nmax={:.4f}, min={:.4f}, mean={:.4f}".format(m_Band,np.max(df_max),np.min(df_min),np.mean(df_mean)))
    plt.title(f"B{m_Band}: x0")
    print("B{}: max={:.4f}, min={:.4f}, mean={:.4f}".format(m_Band, np.max(df_mean),np.min(df_mean),np.mean(df_mean)))
    # plt.savefig(file_path + file_name + '.png')
    print("{:.4f},{:.4f},{:.4f}".format(np.mean(df_min), np.mean(df_max), np.mean((np.asarray(df_max)+np.asarray(df_min))/2)))
    # for i in range(len(df_max)):
    #     print("{:.4f},{:.4f},{:.4f}".format(df_min[i], df_max[i], (df_max[i]+df_min[i])/2))

    plt.show()

def RadCal():
    """
    m_Band = 4
    file_path = fr"D:\SC_PY\Spec_calibration_v2.0\CalData\RadCal\12元合并\第二组\B{m_Band}\\"
    file_name = "Absolute_Rad_cal.tif"

    tif = tifffile.imread(file_path + file_name)
    tif = np.transpose(tif, (2, 0, 1))
    print(f"数组形状: {tif.shape}")
    print(f"数据类型: {tif.dtype}")
    print(f"维度: {tif.ndim}")

    v_name = ["a", "b", "c", "RES", "sigma", "R2", "flag"]
    for i, img_page in enumerate(tif):
        print(f"第{i+1}页/通道的形状: {img_page.shape}")
        df = pds.DataFrame(img_page)
        df.to_csv(file_path + f"B{m_Band}_" + v_name[i] + ".csv", index=False)
    """
    
    m_Band = 4
    m_factor = 'c'
    file_path = fr"D:\SC_PY\Spec_calibration_v2.0\CalData\RadCal\12元合并\第二组\B{m_Band}\\"
    file_name = f"B{m_Band}_{m_factor}"
    flag_filename = "B{0}_flag".format(m_Band)
    df_flag = pds.read_csv(file_path + flag_filename +'.csv').values
    df = pds.read_csv(file_path + file_name +'.csv').values

   
    df_min = []
    df_max = []
    df_mean = []
    sample_valid = []
    plt.figure()
    for i in np.arange(0,len(df)):
        non_df = df[i][df_flag[i]==1]
        if non_df.size != 0:
            # non_df = non_df[(np.mean(non_df)-3*np.std(non_df)<non_df) & (non_df<np.mean(non_df)+3*np.std(non_df))]
            print(f"Samp:{i+1}")  
            sample_valid.append(i+1)
            plt.plot(non_df,'-',lw=0.2)
            df_max.append(np.max(non_df))
            df_min.append(np.min(non_df))
            df_mean.append(np.mean(non_df))
    plt.title("B{}: {}(valid samp{}~{})\nmax={:.4e}, min={:.4e}, mean={:.4e}".
    format(m_Band,m_factor,sample_valid[0],sample_valid[-1],np.max(df_max),np.min(df_min),np.mean(df_mean)), fontsize=10)
    plt.ylabel("W/(m2*sr*um)")
    print("B{}: max={:.4e}, min={:.4e}, mean={:.4e}".format(m_Band, np.max(df_mean),np.min(df_mean),np.mean(df_mean)))
    plt.savefig(file_path + file_name + '.png')

    plt.show()


if __name__ == '__main__':
    RadCal()