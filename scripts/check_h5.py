import h5py, sys
path = r"c:\Users\parsh\OneDrive\Desktop\bidmc_data.mat"
try:
    with h5py.File(path, 'r') as f:
        print('HDF5 keys:', list(f.keys()))
except Exception as e:
    print('h5py read failed:', repr(e))
    sys.exit(1)
