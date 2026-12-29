import os
import numpy as np
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from datasets.dataset_setup import DatasetSetup
from my_utils.utils import train_val_split, image_format_2_rgb


class CINIC10L(Dataset):
    def __init__(self, root, split='train', transform=None):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.indices = None

        cache_img_path = os.path.join(root, f'_cache_{split}_imgs.npy')
        cache_lbl_path = os.path.join(root, f'_cache_{split}_labels.npy')
        if os.path.isfile(cache_img_path) and os.path.isfile(cache_lbl_path):
            self.data = np.load(cache_img_path)
            self.targets = np.load(cache_lbl_path).tolist()
        else:
            image_folder = torchvision.datasets.ImageFolder(root=os.path.join(root, split))
            n = len(image_folder.imgs)
            imgs = np.empty((n, 32, 32, 3), dtype=np.uint8)
            labels = np.empty((n,), dtype=np.int64)
            for idx, (file_path, label) in enumerate(image_folder.imgs):
                with Image.open(file_path) as im:
                    im = im.convert("RGB")
                    if im.size != (32, 32):
                        im = im.resize((32, 32), Image.BILINEAR)
                    imgs[idx] = np.asarray(im, dtype=np.uint8)
                labels[idx] = label
            np.save(cache_img_path, imgs)
            np.save(cache_lbl_path, labels)
            self.data = imgs
            self.targets = labels.tolist()

    def __getitem__(self, index):
        if self.indices is not None:
            real_idx = self.indices[index]
        else:
            real_idx = index
        img = self.data[real_idx]
        label = self.targets[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.targets)


class Cinic10LSetup(DatasetSetup):
    def __init__(self):
        super().__init__()
        self.num_classes = 10
        self.size_bottom_out = 10

    def set_datasets_for_ssl(self, file_path, n_labeled, party_num):
        transforms_ = self.get_transforms()
        base_dataset = CINIC10L(file_path)
        train_labeled_idxs, train_unlabeled_idxs = train_val_split(base_dataset.targets,
                                                                   int(n_labeled / self.num_classes),
                                                                   self.num_classes)
        train_labeled_dataset = CINIC10LLabeled(file_path, train_labeled_idxs, split='train', transform=transforms_)
        train_unlabeled_dataset = CINIC10LUnlabeled(file_path, train_unlabeled_idxs, split='train',
                                                    transform=transforms_)
        train_complete_dataset = CINIC10LLabeled(file_path, None, split='train', transform=transforms_)
        test_dataset = CINIC10LLabeled(file_path, split='test', transform=transforms_)
        print("#Labeled:", len(train_labeled_idxs), "#Unlabeled:", len(train_unlabeled_idxs))
        return train_labeled_dataset, train_unlabeled_dataset, test_dataset, train_complete_dataset

    def get_normalize_transform(self):
        normalize_cinic = transforms.Normalize(mean=[0.47889522, 0.47227842, 0.43047404],
                                               std=[0.24205776, 0.23828046, 0.25874835])
        return normalize_cinic

    def get_transforms(self):
        normalize = self.get_normalize_transform()
        transforms_ = transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])
        return transforms_

    def get_transformed_dataset(self, file_path, party_num=None, train=True):
        if train:
            split = 'train'
        else:
            split = 'test'
        transforms_ = self.get_transforms()
        _cinic10_dataset = CINIC10L(file_path, split, transform=transforms_)
        return _cinic10_dataset

    def clip_one_party_data(self, x, half):
        x = x[:, :, :, :half]
        return x


class CINIC10LLabeled(CINIC10L):

    def __init__(self, root, indexs=None, split='train',
                 transform=None):
        super(CINIC10LLabeled, self).__init__(root, split=split,
                                              transform=transform)
        if indexs is not None:
            self.indices = list(indexs)
            self.targets = [self.targets[i] for i in indexs]


class CINIC10LUnlabeled(CINIC10LLabeled):

    def __init__(self, root, indexs, split='train',
                 transform=None):
        super(CINIC10LUnlabeled, self).__init__(root, indexs, split=split,
                                                transform=transform)
        self.targets = [-1 for _ in range(len(self.targets))]


if __name__ == '__main__':
    dataset = CINIC10L(root='D:/Datasets/CINIC10L')
    print("s")
