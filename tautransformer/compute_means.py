import numpy as np
import h5py
import sys
import os

def main():
    if len(sys.argv) != 2:
        print("Usage: python mycode.py <input>")
        sys.exit(1)

    input_path = sys.argv[1]

    if not os.path.exists(input_path):
            print(f"Error: Input path '{input_path}' does not exist.")
            sys.exit(1)

    print("Processing data file " + input_path)

    idx = [0, 1, 2, 3, 4, 5, 6, 15, 16]
    with h5py.File(input_path, 'r') as f:
        rawds = f['pf_features'] #Should be a VDS of everything combined
        print(f"Size of the dataset: {rawds.shape}")
        ds = rawds[:, idx, :] 
    means = np.full(17, np.nan)
    stds = np.full(17, np.nan)
    

    mask = ~(np.all(ds == 0, axis=1))       # shape [N, P]
    mask_expanded = mask[:, None, :]   # shape [N, 1, P]

    counts = mask.sum()

    # Promote to float64 to avoid overflow
    sums = (ds * mask_expanded).sum(axis=(0,2))
    sumsq = ((ds**2) * mask_expanded).sum(axis=(0,2)) 

    means[idx] = sums / counts
    variances = (sumsq / counts) - means[idx]**2
    stds[idx] = np.sqrt(np.maximum(variances, 0))  # guard against tiny negatives from FP error

    print("Means computed successfully.")
    print("Stds computed successfully.")

    np.savetxt("./means.csv", np.vstack([means, stds]), delimiter=",")

if __name__ == '__main__':
    main()
    print("Process ended successfully.")