import h5py
import numpy as np


def openfile(filename):
    h5_file = h5py.File(filename, "r+")
    print("Open file: "+ filename, '\n', list(h5_file.keys()))
    return h5_file


def file_info(filename):
    h5_file = h5py.File(filename, "r+")
    for name in h5_file:
        print(h5_file[name])
    return


def open_dataset(h5_file, grouppath, datasetpath):
    data_group = h5_file[grouppath]
    dataset = data_group[datasetpath]
    # print("Open dataset: ", data_group[datasetpath])
    return dataset


def outfile_frame(sample_data, frame, filename):
    with open(filename, "ab") as f:
        np.savetxt(f, sample_data[frame, :, :], fmt="%d", delimiter=' ')
    return


def count_zero(sample_data):
    return np.size(sample_data) - np.count_nonzero(sample_data)
