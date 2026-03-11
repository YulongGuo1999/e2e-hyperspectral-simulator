import numpy as np
import math

Rad_ref = [3.8e19, 1.55e19, 8.4e18, 6.4e18]
SNR_ref = [357, 343, 241, 205]


def SNR_Cal0(band, I):
    N = 500
    SNR_ref_t = SNR_ref[band]
    Rad_ref_t = Rad_ref[band]
    SNR_t = SNR_ref_t*math.sqrt((I+N)/(Rad_ref_t+N))
    print(SNR_t)
    return SNR_t


def snr_cal(band, SNR_ref_t):
    N = 500
    Solar_I = [3e20, 1.3e20, 7.75e19, 5.5e19]
    Rad_ref_t = Rad_ref[band]
    Solar_I_t = Solar_I[band]

    SNR_t = SNR_ref_t*math.sqrt((Solar_I_t+N)/(Rad_ref_t+N))
    print(SNR_t)
    return SNR_t


if __name__ == '__main__':
    SNR_Cal0(0,3e20)     # 1003
    SNR_Cal0(1,1.3e20)   # 993
    SNR_Cal0(2,7.75e19)  # 732
    SNR_Cal0(3,5.5e19)   # 600