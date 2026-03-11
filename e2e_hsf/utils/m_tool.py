# 分辨率单位换算
# wl:波长[nm], res:分辨率, res_type:分辨率类型(1:nm->cm-1, else:cm-1->nm)
def res_conversion(wl, res, res_type=None):
    if res_type == 1:
        res_k = 1e7 / wl - 1e7 / (wl + res)  # 波长分辨率[nm] -> 波数分辨率[cm-1]
        print("Wavelength:{}nm\tres_nm:{}nm\tres_k:{}cm-1".format(wl,res,res_k))
        return res_k
    else:
        res_nm = wl * (1 - 1 / (1 + wl * res / 1e7))  # 波数分辨率[cm-1] -> 波长分辨率[nm]
        print("Wavelength:{}nm\tres_k:{}cm-1\tres_nm:{}nm".format(wl,res,res_nm))
        return res_nm


# 光谱辐亮度[W/m^2/nm/sr]转换为光子辐射量形式[photon/s/m^2/um/sr]
# wl:波长列表, radiance:光谱辐亮度[W/m^2/nm/sr]
def rad_photon(wl, radiance):
    radiance_p = []  # [W/m^2/nm/sr]
    h = 6.62607015E-34  # 普朗克常数(J*s)
    c = 2.99792458E8  # 光速(m*s-1)
    for i in range(len(wl)):
        wl_temp = wl[i]
        hv = h * c / (wl_temp / 1E9)
        radiance_p.append(radiance[i] / hv * 1E3)  # [photon/s/m^2/um]
    return radiance_p


res_conversion(1625, 0.27)
