import os.path

import matplotlib.pyplot as plt
import pandas as pds

import RC_GAS


def RC_compare(_intfn0, _intfn1):
    obj0 = RC_GAS.GAS2(_intfn0)
    obj1 = RC_GAS.GAS2(_intfn1)

    Rad0 = obj0.get_BandRad()
    Rad1 = obj1.get_BandRad()

    fig = plt.figure(figsize=(17, 8))
    fig.suptitle('B1-B4 Radiance  {} && {}'.format(_intfn0, _intfn1))
    fig.supylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}$)')
    fig.supxlabel('Wavelength (nm)')
    for i in range(1, 5):
        bandName = 'B%d' % i
        band_WL = Rad0[bandName]['WAVELEN']
        band_Rad0 = Rad0[bandName]['PHOTON']
        band_Rad1 = Rad1[bandName]['PHOTON']
        band_AbDif = band_Rad0 - band_Rad1
        band_ReDif = band_AbDif / band_Rad0 * 100

        if i == 1:
            outData = pds.DataFrame(
                {
                    'WAVELEN(nm)': band_WL,
                    'RelativeVariation': band_ReDif
                }
            )
            outData.to_csv(os.path.join(obj0.DataPath, 'B1_RelVar{}_{}.dat'.format(_intfn0[-14:-4], _intfn1[-14:-4])),
                           sep=',', header=True, index=False)

        ax1 = plt.subplot2grid((11, 6), ((i - 1) * 3, 0), rowspan=2, colspan=2)
        ax1.plot(band_WL, band_Rad0, '-', linewidth=0.5, markersize=0.5)
        ax1.set_title('%s Radiance' % bandName)
        ax2 = plt.subplot2grid((11, 6), ((i - 1) * 3, 2), rowspan=2, colspan=2)
        ax2.set_title('%s Absolute Variation' % bandName)
        # ax2.plot(band_WL1, band_Rad1, '-', linewidth=0.5, markersize=0.5)
        ax2.plot(band_WL, band_AbDif, '-', linewidth=0.5, markersize=0.5)
        ax3 = plt.subplot2grid((11, 6), ((i - 1) * 3, 4), rowspan=2, colspan=2)
        ax3.set_title('%s Relative Variation' % bandName)
        ax3.plot(band_WL, band_ReDif, '-', linewidth=0.5, markersize=0.5)
        ax3.set_ylabel('(%)')
    plt.tight_layout()
    plt.savefig(obj0.DataPath + '\\Figure{}_{}.png'.format(_intfn0[-14:-4], _intfn1[-14:-4]))
    plt.show()


if __name__ == '__main__':
    # int = pds.read_table(
    #     "D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\looog\RelVar1732590501_1732591873.dat"
    #     , sep=',', skiprows=1, header=None, encoding='utf-8').values.transpose()
    # int0 = pds.read_table(
    #     "D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\m_DATA\looog\RelVar1732590501_1732613817.dat"
    #     , sep=',', skiprows=1, header=None, encoding='utf-8').values.transpose()
    #
    # wavelen = int[0]
    # RelVar0 = int[1]
    # RelVar1 = int0[1]
    #
    # peak_id0 = RC_math.find_peak(RelVar0, 0.07)
    # peak_id1 = RC_math.find_peak(RelVar1, 0.08)
    #
    # ReDif_Aver0 = np.average(RelVar0[peak_id0])
    # ReDif_Aver1 = np.average(RelVar1[peak_id1])
    # print(ReDif_Aver0, ReDif_Aver1, ReDif_Aver1 / ReDif_Aver0)
    #
    # plt.figure(figsize=(14, 5))
    # plt.plot(wavelen, RelVar0, 'r-', linewidth=0.6, label='XCO2 = 410~411ppm', )
    # plt.plot(wavelen, RelVar1, 'b-', linewidth=0.6, label='H2O = 7745~7900ppm')
    # # plt.plot(wavelen[peak_id0], RelVar0[peak_id0], 'rx',markersize=4)
    # # plt.plot(wavelen[peak_id1], RelVar1[peak_id1], 'bx',markersize=4)
    # plt.xlabel('Wavelength (nm)', fontsize=12)
    # plt.ylabel('(%)', fontsize=12)
    # plt.legend()
    # plt.show()

    corRadfn0 = r"D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_OUT\WF_59494_1\WCO2_CorRadiance.csv"
    CorRad0 = pds.read_table(corRadfn0, sep=',', skiprows=1, header=None, encoding='utf-8')
    CorRad0['WAVELEN'] = CorRad0[0]
    CorRad0['RAD'] = CorRad0[1]
    CorRad0['PHOTON'] = CorRad0[2]

    corRadfn1 = r"D:\VMware_Share\share\sciatran_from_xm\sciatran-4.5.7\Execute-4.5.7\DATA_OUT\WF_59494_0.997\WCO2_CorRadiance.csv"
    CorRad1 = pds.read_table(corRadfn1, sep=',', skiprows=1, header=None, encoding='utf-8')
    CorRad1['WAVELEN'] = CorRad1[0]
    CorRad1['RAD'] = CorRad1[1]
    CorRad1['PHOTON'] = CorRad1[2]

    Ab_dif = CorRad1['RAD'] - CorRad0['RAD']
    Re_dif = (CorRad1['RAD'] - CorRad0['RAD']) / CorRad1['RAD']
    # peak_id = RC_math.find_peak(Re_dif, 0.0002)
    #
    # PeakNum = len(CorRad1['WAVELEN'][peak_id])
    # ReDif_Aver = np.average(Re_dif[peak_id])
    # SNR_Need = (2 / ReDif_Aver) / math.sqrt(PeakNum)
    # print('PeakNum:{}, ReDif_Aver:{}, SNR_Need:{}'.format(PeakNum, ReDif_Aver, SNR_Need))

    plt.figure(figsize=(12, 5))
    plt.plot(CorRad1['WAVELEN'], Re_dif, 'b.-', linewidth=0.8, markersize=3)
    plt.ylabel('Radiance (photons$\cdot$s$^{-1}\cdot$m$^{-2}\cdot\mu$m$^{-1}\cdot$sr$^{-1}$)', fontsize=12)
    plt.xlabel('Wavelength (nm)', fontsize=12)
    plt.title('Absolute Variation (XCO2=410ppm~411ppm, SZA=30, Albedo=0.3)')
    # plt.figure(figsize=(12, 5))
    # plt.plot(CorRad1['WAVELEN'], Re_dif * 100, 'b.-', linewidth=0.8, markersize=3)
    # plt.ylabel('(%)', fontsize=12)
    # plt.xlabel('Wavelength (nm)', fontsize=12)
    # plt.title('Relative Variation (XCO2=410ppm~411ppm, SZA=30, Albedo=0.3)')
    # plt.plot(CorRad1['WAVELEN'][peak_id], Re_dif[peak_id] * 100, 'rx')
    plt.show()
