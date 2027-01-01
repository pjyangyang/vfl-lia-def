"""
thanks: https://github.com/swapniel99/criteo/blob/master/criteo.py
"""
import os
import torch.utils.data as data
from csv import DictReader
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.dataset_setup import DatasetSetup
from my_utils.utils import train_val_split

import itertools

import warnings

warnings.filterwarnings("ignore")

D = 2 ** 13  # number of weights use for learning
BATCH_SIZE = 1000
header = ['Label', 'i1', 'i2', 'i3', 'i4', 'i5', 'i6', 'i7', 'i8', 'i9', 'i10', 'i11', 'i12', 'i13', 'c1', 'c2', 'c3',
          'c4', 'c5', 'c6', 'c7', 'c8', 'c9', 'c10', 'c11', 'c12', 'c13', 'c14', 'c15', 'c16', 'c17', 'c18', 'c19',
          'c20', 'c21', 'c22', 'c23', 'c24', 'c25', 'c26']

_CRITEO_MEM_CACHE = {}


def _load_criteo_arrays(processed_csv_file_path, total_samples_num=100000):
    """Lossless .npy cache for Criteo CSV so every batch doesn't re-scan a 3.3GB CSV."""
    abs_path = os.path.abspath(processed_csv_file_path)
    n_total = int(total_samples_num)
    cache_key = (abs_path, n_total)
    if cache_key in _CRITEO_MEM_CACHE:
        return _CRITEO_MEM_CACHE[cache_key]

    base_dir = os.path.dirname(abs_path)
    x_cache = os.path.join(base_dir, f'_cache_criteo_{n_total}_x.npy')
    y_cache = os.path.join(base_dir, f'_cache_criteo_{n_total}_y.npy')
    if os.path.isfile(x_cache) and os.path.isfile(y_cache):
        xs = np.load(x_cache, mmap_mode='r')
        ys = np.load(y_cache)
        _CRITEO_MEM_CACHE[cache_key] = (xs, ys)
        return xs, ys

    print(f"[Criteo] Building one-time lossless .npy cache from {abs_path} ({n_total} rows)...")
    chunks_x = []
    chunks_y = []
    read_rows = 0
    is_uint8 = True
    for chunk in pd.read_csv(abs_path, chunksize=10000, nrows=n_total):
        y_col = chunk.iloc[:, -1].values.astype(np.int64)
        x_vals = chunk.iloc[:, :-1].values
        if is_uint8:
            if (x_vals.min() < 0) or (x_vals.max() > 255) or not np.all(x_vals == np.floor(x_vals)):
                is_uint8 = False
        chunks_x.append(x_vals.astype(np.uint8 if is_uint8 else np.float32))
        chunks_y.append(y_col)
        read_rows += len(y_col)
        if read_rows >= n_total:
            break
    if not is_uint8:
        chunks_x = [c.astype(np.float32) for c in chunks_x]
    xs = np.concatenate(chunks_x, axis=0)
    ys = np.concatenate(chunks_y, axis=0)
    np.save(x_cache, xs)
    np.save(y_cache, ys)
    print(f"[Criteo] Cached shape={xs.shape}, dtype={xs.dtype} -> {x_cache}")
    xs = np.load(x_cache, mmap_mode='r')
    _CRITEO_MEM_CACHE[cache_key] = (xs, ys)
    return xs, ys


def get_csv_row_by_index(reader, index):
    row = itertools.islice(reader, index - 1, index).__next__()
    return row


class Criteo(data.Dataset):

    def __init__(self, processed_csv_file_path, batch_size=BATCH_SIZE, train=True,
                 total_samples_num=1e5, test_size=0.2, start_row=0):
        """
        Args:
            processed_csv_file_path (string): Path to the criteo.csv file.
        """
        self.xs, self.ys = _load_criteo_arrays(processed_csv_file_path, total_samples_num=100000)
        avail = len(self.ys) - int(start_row)
        self.total_samples_num = min(int(total_samples_num), avail)
        self.start_row = int(start_row)
        self.test_size = test_size
        self.train_samples_num = int(self.total_samples_num * (1 - self.test_size))
        self.test_samples_num = int(self.total_samples_num * self.test_size)
        self.train_batches_num = int(self.train_samples_num / batch_size)
        self.test_batches_num = int(self.test_samples_num / batch_size)
        self.train = train
        self.processed_csv_file_path = processed_csv_file_path
        self.batch_size = batch_size

    def __len__(self):
        if self.train:
            return self.train_batches_num
        else:
            return self.test_batches_num

    def __getitem__(self, index):
        n_batches = len(self)
        if index < 0 or index >= n_batches:
            raise IndexError(f"Criteo batch index {index} out of range [0, {n_batches})")
        if self.train:
            batch_idx = index
        else:
            batch_idx = index + self.train_batches_num

        row_start = self.start_row + batch_idx * self.batch_size
        row_end = row_start + self.batch_size
        feat_ = np.array(self.xs[row_start:row_end], dtype=np.float32, copy=True)
        label_ = np.array(self.ys[row_start:row_end], dtype=np.int64, copy=True)
        return torch.from_numpy(feat_), torch.from_numpy(label_)


class CriteoSetup(DatasetSetup):

    def __init__(self):
        super().__init__()
        self.num_classes = 2
        self.size_bottom_out = 4

    def set_datasets_for_ssl(self, file_path, n_labeled, party_num=None):
        train_labeled_dataset = CriteoLabeled(file_path, n_labeled, train=True)
        train_unlabeled_dataset = CriteoUnlabeled(file_path, n_labeled, train=True)
        train_complete_dataset = Criteo(file_path, train=True)
        test_dataset = Criteo(file_path, train=False)
        print("#Labeled:", len(train_labeled_dataset),
              "#Unlabeled:", len(train_unlabeled_dataset))
        return train_labeled_dataset, train_unlabeled_dataset, test_dataset, train_complete_dataset

    def get_transforms(self):
        transforms_ = transforms.Compose([
            transforms.ToTensor(),
        ])
        return transforms_

    def get_transformed_dataset(self, file_path, party_num=None, train=True):
        _dataset = Criteo(file_path, batch_size=BATCH_SIZE, train=train)
        return _dataset

    def clip_one_party_data(self, x, half):
        x = x[:, :half]
        return x


class CriteoLabeled(Criteo):

    def __init__(self, file_path, n_labeled, train=True):
        bs = min(100, int(n_labeled))
        super(CriteoLabeled, self).__init__(
            file_path, batch_size=bs, train=train,
            total_samples_num=n_labeled, test_size=0., start_row=0
        )


class CriteoUnlabeled(Criteo):

    def __init__(self, file_path, n_labeled, train=True):
        # Strictly within the 80,000 training samples (rows n_labeled .. 79,999)
        bs = min(100, int(n_labeled))
        super(CriteoUnlabeled, self).__init__(
            file_path, batch_size=bs, train=train,
            total_samples_num=80000 - int(n_labeled), test_size=0., start_row=int(n_labeled)
        )
        self.n_labeled = int(n_labeled)


if __name__ == "__main__":

    path = 'D:/Datasets/Criteo/criteo.csv'
    dataset = Criteo(path, batch_size=5, train=True)
    print('dataset constructed')
    print(f'len dataset:{len(dataset)}')

    feat, label = dataset[10]
    print(f"len feat:{len(feat)}")
    print(f"feat:{feat}")
    print(f"label:{label}")

    # data_loader = DataLoader(dataset, 4)
    # print('dataloader constructed')
    for feat, label in dataset:
        print(f"feat.shape:{feat.shape}")
        print(f"label:{label}")
        # break
