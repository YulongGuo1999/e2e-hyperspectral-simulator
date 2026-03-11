import sys

if __name__ == '__main__':
    TYPE = int(sys.argv[1])
    ControlProf_File = r'/mnt/share/sciatran_from_xm/sciatran-4.5.7/Execute-4.5.7/control_prof.inp'
    print("__main__ TYPE:", TYPE)
    if TYPE == 0:
        xco2 = sys.argv[2]
        co2pof_fn = '~/DATA_BASES/USER_PROFILES/RC/US/usstandard_xco{}.dat'.format(xco2)
        with open(ControlProf_File, 'r+') as inpfile:
            lines = inpfile.readlines()
            for line in lines:
                if 'Trace gas replacement profiles' in line and '#' not in line:
                    keyIndex = lines.index(line)
                    value = ", 'CO2', 'vmr', 1, 7'"
                    lines[keyIndex + 2] = "'" + co2pof_fn + "'" + value + '\n'
                    print('Trace gas replacement profiles: ', "'" + co2pof_fn + "'" + value)
            inpfile.close()
        with open(ControlProf_File, 'w+') as inpfile:
            for line in lines:
                inpfile.write(line)
            print("Change File: ", ControlProf_File)
            inpfile.close()
