# Thank you https://github.com/leemengtaiwan/tiny-imagenet/blob/master/TinyImageNet.py
# Libraries

import os
import glob
import numpy as np

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from datasets.dataset_setup import DatasetSetup
from my_utils.utils import train_val_split, image_format_2_rgb

EXTENSION = 'JPEG'
NUM_IMAGES_PER_CLASS = 500
CLASS_LIST_FILE = 'wnids.txt'
VAL_ANNOTATION_FILE = 'val_annotations.txt'

_TINYIMAGENET_MEM_CACHE = {}


class TinyImageNet(Dataset):
    """Tiny ImageNet data set available from `http://cs231n.stanford.edu/tiny-imagenet-200.zip`.
    Uses lossless one-time .npy caching (64x64 RGB uint8) to eliminate 100k JPEG disk IO per epoch.
    """

    def __init__(self, root, split='train', transform=None, in_memory=False):
        self.root = os.path.expanduser(root)
        self.split = split
        self.transform = transform
        self.in_memory = in_memory
        self.split_dir = os.path.join(self.root, self.split)
        self.indices = None

        cache_key = (os.path.abspath(self.root), self.split)
        cache_img_path = os.path.join(self.root, f'_cache_{self.split}_imgs.npy')
        cache_lbl_path = os.path.join(self.root, f'_cache_{self.split}_labels.npy')

        if self.split in ('train', 'val'):
            if cache_key in _TINYIMAGENET_MEM_CACHE:
                self.data, cached_targets = _TINYIMAGENET_MEM_CACHE[cache_key]
                self.targets = list(cached_targets)
            elif os.path.isfile(cache_img_path) and os.path.isfile(cache_lbl_path):
                self.data = np.load(cache_img_path, mmap_mode='r')
                cached_targets = np.load(cache_lbl_path).tolist()
                _TINYIMAGENET_MEM_CACHE[cache_key] = (self.data, cached_targets)
                self.targets = list(cached_targets)
            else:
                image_paths = sorted(glob.iglob(os.path.join(self.split_dir, '**', '*.%s' % EXTENSION), recursive=True))
                with open(os.path.join(self.root, CLASS_LIST_FILE), 'r') as fp:
                    label_texts = sorted([text.strip() for text in fp.readlines()])
                label_text_to_number = {text: i for i, text in enumerate(label_texts)}
                fname_to_label = {}
                if self.split == 'train':
                    for label_text, i in label_text_to_number.items():
                        for cnt in range(NUM_IMAGES_PER_CLASS):
                            fname_to_label['%s_%d.%s' % (label_text, cnt, EXTENSION)] = i
                elif self.split == 'val':
                    with open(os.path.join(self.split_dir, VAL_ANNOTATION_FILE), 'r') as fp:
                        for line in fp.readlines():
                            terms = line.split('\t')
                            file_name, label_text = terms[0], terms[1]
                            fname_to_label[file_name] = label_text_to_number[label_text]

                n = len(image_paths)
                print(f"[TinyImageNet] Building lossless .npy cache for split='{self.split}' ({n} images)...")
                imgs = np.empty((n, 64, 64, 3), dtype=np.uint8)
                labels = np.empty((n,), dtype=np.int64)
                for idx, p in enumerate(image_paths):
                    with Image.open(p) as im:
                        im = im.convert("RGB")
                        if im.size != (64, 64):
                            im = im.resize((64, 64), Image.BILINEAR)
                        imgs[idx] = np.asarray(im, dtype=np.uint8)
                    labels[idx] = fname_to_label[os.path.basename(p)]
                np.save(cache_img_path, imgs)
                np.save(cache_lbl_path, labels)
                print(f"[TinyImageNet] Cached {cache_img_path} ({imgs.shape})")
                self.data = np.load(cache_img_path, mmap_mode='r')
                cached_targets = labels.tolist()
                _TINYIMAGENET_MEM_CACHE[cache_key] = (self.data, cached_targets)
                self.targets = list(cached_targets)
        else:
            self.image_paths = sorted(glob.iglob(os.path.join(self.split_dir, '**', '*.%s' % EXTENSION), recursive=True))
            self.data = None
            self.targets = []

    def __len__(self):
        if self.split == 'test':
            return len(self.image_paths)
        return len(self.targets)

    def __getitem__(self, index):
        if self.split == 'test':
            img = Image.open(self.image_paths[index]).convert("RGB")
            return self.transform(img) if self.transform else img
        real_idx = self.indices[index] if self.indices is not None else index
        img = np.array(self.data[real_idx], copy=True)
        label = self.targets[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def __repr__(self):
        fmt_str = 'Dataset ' + self.__class__.__name__ + '\n'
        fmt_str += '    Number of datapoints: {}\n'.format(self.__len__())
        fmt_str += '    Split: {}\n'.format(self.split)
        fmt_str += '    Root Location: {}\n'.format(self.root)
        return fmt_str


class TinyImageNetSetup(DatasetSetup):

    def __init__(self):
        super().__init__()
        self.num_classes = 200
        self.size_bottom_out = 200

    def set_datasets_for_ssl(self, file_path, n_labeled, party_num=None):
        transforms_ = self.get_transforms()
        base_dataset = TinyImageNet(file_path, split='train')
        train_labeled_idxs, train_unlabeled_idxs = train_val_split(base_dataset.targets,
                                                                   int(n_labeled / self.num_classes),
                                                                   self.num_classes)
        train_labeled_dataset = TinyImageNetLabeled(file_path, train_labeled_idxs, split='train',
                                                    transform=transforms_)
        train_unlabeled_dataset = TinyImageNetUnlabeled(file_path, train_unlabeled_idxs, split='train',
                                                        transform=transforms_)
        train_complete_dataset = TinyImageNetLabeled(file_path, None, split='train', transform=transforms_)
        test_dataset = TinyImageNetLabeled(file_path, split='val', transform=transforms_)
        print("#Labeled:", len(train_labeled_idxs), "#Unlabeled:", len(train_unlabeled_idxs))
        return train_labeled_dataset, train_unlabeled_dataset, test_dataset, train_complete_dataset

    def get_normalize_transform(self):
        normalize_ = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                          std=[0.229, 0.224, 0.225])
        return normalize_

    def get_transforms(self):
        normalize = self.get_normalize_transform()
        transforms_ = transforms.Compose([
            transforms.ToTensor(),
            normalize
        ])
        return transforms_

    def get_transformed_dataset(self, file_path, party_num=None, train=True):
        split = 'train' if train else 'val'
        transforms_ = self.get_transforms()
        _tiny_imagenet_dataset = TinyImageNet(file_path, split, transform=transforms_)
        return _tiny_imagenet_dataset

    def clip_one_party_data(self, x, half):
        x = x[:, :, :, :half]
        return x


class TinyImageNetLabeled(TinyImageNet):

    def __init__(self, root, indexs=None, split='train', transform=None):
        super(TinyImageNetLabeled, self).__init__(root, split=split,
                                                  transform=transform)
        if indexs is not None:
            self.indices = list(indexs)
            self.targets = [self.targets[i] for i in indexs]


class TinyImageNetUnlabeled(TinyImageNetLabeled):

    def __init__(self, root, indexs, split='train',
                 transform=None):
        super(TinyImageNetUnlabeled, self).__init__(root, indexs, split=split,
                                                    transform=transform)
        self.targets = [-1 for _ in range(len(self.targets))]


if __name__ == '__main__':
    normalize_imagenet = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    augmentation = transforms.RandomApply([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomResizedCrop(64)], p=.8)

    training_transform = transforms.Compose([
        transforms.Lambda(image_format_2_rgb),
        augmentation,
        transforms.ToTensor(),
        normalize_imagenet])

    test_transform = transforms.Compose([
        transforms.Lambda(image_format_2_rgb),
        transforms.ToTensor(),
        normalize_imagenet])

    dataset_train = TinyImageNet(root='D:\\Datasets\\tiny-imagenet-200',
                                 split='train')
    dataset_test = TinyImageNet(root='D:\\Datasets\\tiny-imagenet-200',
                                split='val')
    train_loader = torch.utils.data.DataLoader(
        dataset=dataset_train,
        batch_size=1, shuffle=True,
        num_workers=4, pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        dataset=dataset_test,
        batch_size=1, shuffle=False,
        num_workers=4, pin_memory=True
    )
    print("len train loader:", len(train_loader))
    for batch_id, (data, target) in enumerate(train_loader):
        print("batch_id:", batch_id)
        # print("batch datasets:", data)
        print("batch datasets shape:", data.shape)
        print("batch target:", target)
        break
    print("\n\n test-->")
    print("len test loader:", len(test_loader))
    for batch_id, (data, target) in enumerate(test_loader):
        print("batch_id:", batch_id)
        # print("batch datasets:", data)
        print("batch datasets shape:", data.shape)
        print("batch target:", target)
        break
    for data, target in test_loader:
        # print("batch datasets:", data)
        print("batch datasets shape:", data.shape)
        print("batch target:", target)
        break
