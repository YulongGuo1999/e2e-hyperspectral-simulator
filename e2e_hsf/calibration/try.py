import numpy as np
import matplotlib.pyplot as plt

c = 3 * 1e8
# V_rel = 7 * 1e3
V_rel = [7 * 1e3 * (1 + i / 100) for i in np.arange(-5, 6, 1)]
# print(V_rel)


wl0_ABO2 = np.arange(757.5, 772.5, 1)
wl0_WCO2 = np.arange(1595, 1625, 1)
wl0_SCO2 = np.arange(2040, 2080, 1)

wl0 = [wl0_ABO2, wl0_WCO2, wl0_SCO2]
band_name = ['O2A', 'WCO2', 'SCO2']

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for (i, wl0_i) in zip(range(3), wl0):
    shift = []
    for v_i in V_rel:
        f0 = wl0_i * c
        f1 = f0 * (1 + v_i / c)
        wl1 = f1 / c
        shift.append((wl1 - wl0_i)[int(len(wl0_i) / 2)])
        if v_i == 7 * 1e3:
            pp = (wl1 - wl0_i)[int(len(wl0_i) / 2)]
    print(shift)
    print(pp, shift[-1] - pp)
    ax[i].plot(V_rel, shift, '.-')
    # ax[i].plot(V_rel[5],shift[5],'rx')
    # ax[i].set_xlabel("V_rel/m$^{-1}\cdot$m$")
    ax[i].set_xlabel("V_rel (m$\cdot$s$^{-1}$)")
    ax[i].set_ylabel("Doppler shift (nm)")
    ax[i].set_title(band_name[i])

plt.tight_layout()
plt.show()

# fig, ax = plt.subplots(1, 3, figsize=(12, 3))
# for (i,wl0_i) in zip(range(3),wl0):
#     f0 = wl0_i * c
#     f1 = f0 * (1 + V_rel / c)
#     wl1 = f1 / c
#
#     ax[i].plot(wl0_i, wl1-wl0_i)
#     ax[i].set_xlabel("Wavelength (nm)")
#     ax[i].set_ylabel("Doppler shift (nm)")
#     ax[i].set_title(band_name[i])
#     print((wl1-wl0_i)[0],(wl1-wl0_i)[-1],(wl1-wl0_i)[-1]-(wl1-wl0_i)[0])
#     print(np.average((wl1-wl0_i)))
# plt.tight_layout()
# plt.show()
