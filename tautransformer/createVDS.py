import sys
from os.path import exists
from glob import glob
import h5py
import os

'''
Using python createVDS.py <input_path> <output_name> (optional) you take all h5 files from the
input path and you put them all in a VDS in the same path.
Note: all h5 files need to have the same datasets with the same names in order to work
'''

def create_vds(files, dataset_names, shapes, dtypes, output_path):
    """Create a VDS file from a list of HDF5 files."""
    if not files:
        print(f"No files for {output_path}, skipping...")
        return

    layouts = {}
    for name in dataset_names:
        total_len = sum(h5py.File(f, 'r')[name].shape[0] for f in files)
        layouts[name] = h5py.VirtualLayout(shape=(total_len, *shapes[name][1:]), dtype=dtypes[name])

    for name in dataset_names:
        start = 0
        for file in files:
            with h5py.File(file, 'r') as f:
                length = f[name].shape[0]
                layouts[name][start:start+length] = h5py.VirtualSource(file, name, shape=f[name].shape)
                start += length

    with h5py.File(output_path, 'w') as f:
        for name in dataset_names:
            f.create_virtual_dataset(name, layouts[name])

    print(f"VDS created: {output_path}")


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python createVDS.py <input_path> <output_name>")
        sys.exit(1)

    input_path = sys.argv[1]

    if not exists(input_path):
        print(f"Error: Input path '{input_path}' does not exist.")
        sys.exit(1)

    if len(sys.argv) == 3:
        base_output = sys.argv[2]
    else:
        base_output = "output"

    print(f"Reading files in {input_path}")
    files = glob(os.path.join(input_path, 'jets*.h5'))
    if not files:
        print("Files not found.")
        sys.exit(1)

    # Separate files by _15 ending
    files_15 = [f for f in files if f.endswith('_15.h5')]
    files_other = [f for f in files if not f.endswith('_15.h5')]

    # Use the first file (from either group) to extract dataset structure
    ref_file = files[0]
    with h5py.File(ref_file, 'r') as f:
        dataset_names = list(f.keys())
        shapes = {name: f[name].shape for name in dataset_names}
        dtypes = {name: f[name].dtype for name in dataset_names}

    # Create two VDS files
    create_vds(files_15, dataset_names, shapes, dtypes, os.path.join(input_path, f"{base_output}_signal.h5"))
    create_vds(files_other, dataset_names, shapes, dtypes, os.path.join(input_path, f"{base_output}_bk.h5"))


if __name__ == '__main__':
    main()
    print("All VDS files created successfully.")
