import random
import numpy as np
import RC_define

H = 6.62607015E-34  # 普朗克常数h,J*s
C = 299792458  # 真空中光速, m/s
SIG2FWHM = 1.6651092223153954  # 2*np.sqrt(np.log(2))
FWHM2SIG = 0.41627730557884884  # 1/2*np.sqrt(np.log(2))
BOLTZ_K = 1.380649E-23  # Boltzmann const J/K
ELEC_Q = 1.602176634E-19  # electron Q. C
SOLAR_R = 6.955E8  # solar radius
MDSE = 1.4959787E11  # mean distance from solar to earth
SOLAR_MSR = 6.790368157462676e-05  # solar Steradian to eath ,lblrtm use 6.8E-5


class Sensor():
    def __init__(self, _bname):
        BandInfo = RC_define.InstruInfo
        self.m_wavelength_box = None
        # d:detector size,(m)
        self.d = 2.4E-5
        # f:optical system focal length,(m)
        self.f = 3
        # D:optical pupil size(m)
        self.D = 1.5
        # Tau:optical transparent rate (tau)
        self.Tau = 0.55
        # Eta:Photoelectric conversion efficiency (QE)
        self.Eta = 0.85
        # IT: integrade time
        # self.IT=0.0002857 #2m/it VS. 7km/s
        self.IT = 0.333
        # OH: orbit height(m)
        self.OH = 8.36E5
        ####band info
        self.Band = {'type': 'MULTIBAND',  # SINGLEBAND
                     'bands': 0,
                     'c_wavelength': [],  # center wavelength
                     'fwhm': [],
                     'shape': 'GS'}  # GS,SINC,LOLUNZ

        # detector Temperature (K)
        self.DT = 145
        # detector reverse bias resistance
        self.RBR = 5.0E6
        # output circuit Gain
        self.OG = 4
        # Integrade Capicity
        self.IC = 5.0E-12
        # Readout end NEDV
        self.NEDV = 1.0E-5
        # Full Well Electron Count (Q)
        self.QFW = 1.0E-13
        # Quntity bit number
        self.QB = 12
        # fwhm (um)
        self.fwhm = BandInfo[_bname][2] * 1e-3
        # Number of pixel merges
        self.Npm = 12
        # correction factor
        self.cf = 0.615

    @property
    def tau(self):
        return self.Tau

    @property
    def eta(self):
        return self.Eta

    '''
    @brief calculate S_e's const efficiency
    \piA_dT_int\D^2/(4hcf^2)
    '''

    def ENPARAM(self):
        # ENPARAM = d^2*it*D^2*pi/(4F^2)
        ENPARAM = 0.25 * np.pi * (self.d ** 2) * self.IT * (self.D ** 2) / (self.f ** 2)
        return ENPARAM

    '''
    PEC = ENPARAM*L*tau*QE*fwhm
    '''
    def PhotonElecCount(self, _Se):
        # PEC = np.array(self.ENPARAM() * _Se * self.tau * self.eta * self.fwhm)
        PEC = np.array(self.ENPARAM() * _Se * self.tau * self.eta * self.fwhm * self.Npm) * self.cf
        return PEC

    def ThermElecCount(self):
        TEC = 2 * BOLTZ_K * self.DT * self.IT / (self.RBR * ELEC_Q ** 2)
        return TEC

    def ReadElecCount(self):
        REC = self.OG ** 2 * self.IC * BOLTZ_K * self.DT / (ELEC_Q ** 2)
        return REC

    def ModElecCount(self):
        MEC = self.IC ** 2 * (self.NEDV ** 2) / ELEC_Q ** 2
        return MEC

    def QElecCount(self):
        QEC = self.QFW ** 2 / ((ELEC_Q ** 2) * (2 ** self.QB) * 12)
        return QEC


def power_photon(wl, p):
    hv = H * C / (wl / 1E9)
    return p / hv


def snr_cal(bname, bSe):
    sensor = Sensor(bname)
    Se = bSe
    NSe = sensor.PhotonElecCount(Se)  # 输入光子数
    ThermNe = sensor.ThermElecCount()
    ReadNe = sensor.ReadElecCount()
    QNe = sensor.QElecCount()
    ModNe = sensor.ModElecCount()
    # Noise_SE = ThermNe + ReadNe + QNe + ModNe
    Noise_SE = 10000
    # print('ThermNe:{}\nReadNe:{}\nQNe:{}\nModNe:{}\nNoise_SE:{}\n'.format(ThermNe, ReadNe, QNe, ModNe, Noise_SE))
    # print('NSe:{}'.format(NSe))
    snr = NSe / np.sqrt(NSe + Noise_SE)
    return snr


# @给数组内元素值随机增加高斯随机噪声
def gaussian_noise(m_array, SNR):
    def gaussian_noise_kernel(_noise_a, level):
        a = _noise_a  # 噪声峰值
        b = 0
        sigma = 0.5
        x = np.linspace(-3 * sigma, 3 * sigma, level)
        y = a * np.exp(-np.power(((x - b) / (np.power(2, 0.5) * sigma)), 2.))
        return y

    arr = np.array(m_array)
    levels = 10  # 噪声水平数量
    for i in range(len(arr)):
        noise_a = arr[i] / SNR[i]
        noise_kernel = gaussian_noise_kernel(noise_a, levels)
        noise = noise_kernel[random.randint(int(levels / 2) - 2, int(levels / 2) + 1)]
        arr[i] = arr[i] + noise * random.choice([-1, 1])  # 信号叠加噪声值
    return arr

if __name__ == '__main__':
    print(power_photon(756.5,0.0123))
