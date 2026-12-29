"""
https://github.com/BayesWatch/cinic-10/blob/master/notebooks/enlarge-train-set.ipynb
"""
import argparse
import glob
import os
from shutil import copyfile


def enlarge_cinic10(cinic_directory, enlarge_directory):
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    sets = ['train', 'valid', 'test']
    os.makedirs(os.path.join(enlarge_directory, 'train'), exist_ok=True)
    os.makedirs(os.path.join(enlarge_directory, 'test'), exist_ok=True)

    for c in classes:
        os.makedirs(os.path.join(enlarge_directory, 'train', c), exist_ok=True)
        os.makedirs(os.path.join(enlarge_directory, 'test', c), exist_ok=True)

    for s in sets:
        for c in classes:
            source_directory = os.path.join(cinic_directory, s, c)
            filenames = glob.glob(os.path.join(source_directory, '*.png'))
            target_split = 'train' if s in ('train', 'valid') else 'test'
            for fn in filenames:
                dest_fn = os.path.join(enlarge_directory, target_split, c, os.path.basename(fn))
                if not os.path.exists(dest_fn):
                    copyfile(fn, dest_fn)
            print("----{} done ({} files).".format(c, len(filenames)))
        print("--{} done".format(s))
    print("[All done]")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enlarge CINIC-10 train set by merging train + valid')
    parser.add_argument('--cinic-dir', type=str, default='../../../data/CINIC10')
    parser.add_argument('--out-dir', type=str, default='../../../data/CINIC10-L')
    args = parser.parse_args()
    enlarge_cinic10(args.cinic_dir, args.out_dir)
