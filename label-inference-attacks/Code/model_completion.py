"""
MixMatch Pytorch
"""
from __future__ import print_function
import argparse
import ast
import os
import shutil
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data as data
import torch.nn.functional as F
import models.bottom_model_plus as models
from my_utils import AverageMeter, accuracy, mkdir_p, precision_recall
import datasets.get_dataset as get_dataset
import dill
import copy
from vfl_framework import VflFramework
from vfl_framework_for_idc import IdcVflFramework

parser = argparse.ArgumentParser(description='Model Completion')
# dataset paras
parser.add_argument('--dataset-name', default="Criteo", type=str,
                    choices=['CIFAR10', 'CIFAR100', 'TinyImageNet', 'CINIC10L', 'BC_IDC', 'Criteo', 'BCW'])
parser.add_argument('--dataset-path', default='D:/Datasets/Criteo/criteo.csv', type=str)
'''
'D:/Datasets/CIFAR10'
'D:/Datasets/CIFAR100'
'D:/Datasets/TinyImageNet'
'D:/Datasets/CINIC10L'
'D:/Datasets/BC_IDC'
'D:/Datasets/Criteo/criteo.csv'
'D:/Datasets/BreastCancerWisconsin/wisconsin.csv'
'''
# attacker's knowledge paras
parser.add_argument('--n-labeled', type=int, default=100,
                    help='Number of labeled data')  # cifar-40, liver-10, TinyImageNet-600
# inference head paras
parser.add_argument('--num-layer', type=int, default=1,
                    help='number of layers of the inference head')
parser.add_argument('--use-bn', type=ast.literal_eval, default=True,
                    help='Inference head use batchnorm or not')
parser.add_argument('--activation_func_type', type=str, default='ReLU',
                    help='Activation function type of the inference head',
                    choices=['ReLU', 'Sigmoid', 'None'])
# vfl paras
parser.add_argument('--party-num', help='party-num',
                    type=int, default=2)
parser.add_argument('--half', help='number of the adversary\'s features. For image datasets except IDC, this para '
                                   'represents number of pixels. For IDC, this para represents number of images( in'
                                   'this case it must be lower than party-num. For numeric datasets, it represents'
                                   'number of numeric features.'
                                   'You can change this para (lower that party_num) to evaluate the sensitivity of our '
                                   'attack.',
                    type=int, default=4096)  # choices=[16, 14, 32, 1->party_num]. CIFAR10-16, Liver-14, TinyImageNet-32
# checkpoints paras (used for trained bottom model in our attack)
parser.add_argument('--resume-dir',
                    default='D:/MyCodes/label_inference_attacks_against_vfl/saved_experiment_results'
                            '/saved_models/',
                    type=str, metavar='PATH',
                    help='path to latest checkpoint', )
parser.add_argument('--resume-name',
                    default='Criteo_saved_framework_lr=0.05_normal_half=4096.pth',
                    type=str, metavar='NAME',
                    help='file name of the latest checkpoint', )
parser.add_argument('--out', default=None,  # 'result'
                    help='Directory to output the best checkpoint')
# evaluation paras
parser.add_argument('--k', help='top k accuracy',
                    type=int, default=2)
# training paras
parser.add_argument('--batch-size', default=16, type=int, metavar='N',
                    help='train batchsize')  # CIFAR10/ImageNet-32
parser.add_argument('--epochs', default=10, type=int, metavar='N',
                    help='number of total epochs to run')  # cifar-5, BC_IDC-1, liver-5
parser.add_argument('--lr', '--learning-rate', default=2e-3, type=float,
                    metavar='LR', help='initial learning rate')  # CIFAR10 2e-3
parser.add_argument('--gpu', default='0', type=str,
                    help='id(s) for CUDA_VISIBLE_DEVICES')
parser.add_argument('--manualSeed', type=int, default=42, help='manual seed')
parser.add_argument('--val-iteration', type=int, default=1024,#1024
                    help='Number of labeled data')
parser.add_argument('--alpha', default=0.75, type=float)
parser.add_argument('--lambda-u', default=50, type=float)
parser.add_argument('--T', default=0.8, type=float)
parser.add_argument('--ema-decay', default=0.999, type=float)
# print paras
parser.add_argument('--print-to-txt', default=0, type=int, choices=[0, 1], help='save all outputs to txt or not')

args = parser.parse_args()
args.resume = args.resume_dir + f'{args.dataset_name}_saved_models/' + args.resume_name
args.out = args.resume_dir + f'{args.dataset_name}_saved_models/'
state = {k: v for k, v in args._get_kwargs()}

# Use CUDA
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
use_cuda = torch.cuda.is_available()

# Random seed
if args.manualSeed is None:
    args.manualSeed = random.randint(1, 10000)
random.seed(args.manualSeed)
np.random.seed(args.manualSeed)
torch.manual_seed(args.manualSeed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.manualSeed)
    torch.cuda.manual_seed_all(args.manualSeed)

best_acc = 0  # best test accuracy


class FastGpuSslLoader:
    """Lossless batch loader for MixMatch on CIFAR10/CIFAR100/CINIC10L/TinyImageNet."""

    def __init__(self, images_hwc_uint8, targets, batch_size, shuffle=False, drop_last=False,
                 indices=None, mean=None, std=None, resident_on_gpu=True):
        self.resident_on_gpu = resident_on_gpu
        self.indices = np.asarray(indices, dtype=np.int64) if indices is not None else None
        if resident_on_gpu:
            imgs = images_hwc_uint8[indices] if indices is not None else images_hwc_uint8
            arr = np.ascontiguousarray(np.transpose(imgs, (0, 3, 1, 2)))
            self.x = torch.from_numpy(arr).cuda(non_blocking=True)
            self.y = torch.as_tensor(targets, dtype=torch.long, device='cuda')
        else:
            self.x = images_hwc_uint8
            self.y = np.asarray(targets, dtype=np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.n = len(self.y)
        if mean is not None and std is not None:
            self.mean = torch.tensor(mean, dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
        else:
            self.mean = None
            self.std = None

    def __len__(self):
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        limit = (self.n // self.batch_size) * self.batch_size if self.drop_last else self.n
        if self.resident_on_gpu:
            perm = torch.randperm(self.n, device='cuda') if self.shuffle else None
            for start in range(0, limit, self.batch_size):
                end = min(start + self.batch_size, self.n)
                if perm is not None:
                    idx = perm[start:end]
                    bx = self.x.index_select(0, idx).float().div_(255.0)
                    by = self.y.index_select(0, idx)
                else:
                    bx = self.x[start:end].float().div_(255.0)
                    by = self.y[start:end]
                if self.mean is not None:
                    bx.sub_(self.mean).div_(self.std)
                yield bx, by
        else:
            perm = np.random.permutation(self.n) if self.shuffle else None
            for start in range(0, limit, self.batch_size):
                end = min(start + self.batch_size, self.n)
                local_idx = perm[start:end] if perm is not None else slice(start, end)
                real_idx = self.indices[local_idx] if self.indices is not None else local_idx
                bx_np = np.ascontiguousarray(np.transpose(self.x[real_idx], (0, 3, 1, 2)))
                by_np = self.y[local_idx]
                bx = torch.from_numpy(bx_np).cuda(non_blocking=True).float().div_(255.0)
                by = torch.from_numpy(by_np).cuda(non_blocking=True)
                if self.mean is not None:
                    bx.sub_(self.mean).div_(self.std)
                yield bx, by


def main():
    if args.batch_size > args.n_labeled:
        raise Exception("args.batch_size must be smaller than args.n_labeled")

    global best_acc
    if args.out and not os.path.isdir(args.out):
        mkdir_p(args.out)

    print(args)

    # datasets settings
    print('==> Preparing {}'.format(args.dataset_name))
    dataset_setup = get_dataset.get_dataset_setup_by_name(args.dataset_name)
    size_bottom_out = dataset_setup.size_bottom_out
    num_classes = dataset_setup.num_classes
    clip_function = dataset_setup.clip_one_party_data
    zip_ = get_dataset.get_datasets_for_ssl(dataset_name=args.dataset_name, file_path=args.dataset_path,
                                            n_labeled=args.n_labeled, party_num=args.party_num)
    train_labeled_set, train_unlabeled_set, test_set, train_complete_dataset = zip_

    # Don't use these codes if you wanna speed.
    # if args.dataset_name == 'Criteo':
    #     args.val_iteration = len(train_unlabeled_set)
    # else:
    #     args.val_iteration = int(len(train_unlabeled_set) / args.batch_size)
    # print(f"args.val_iteration:{args.val_iteration}")

    if num_classes == 4:
        import matplotlib
        from sklearn.manifold import TSNE
        import pandas as pd
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        labeled_train_data_a_tsne = TSNE()
        labeled_train_data_a_tsne.fit_transform(train_labeled_set.train_data)
        df_train_data_a_tsne = pd.DataFrame(labeled_train_data_a_tsne.embedding_, index=train_labeled_set.train_labels)
        # plot the TSNE result
        #           0        1        2        3        4       5       6           7             8        9
        colors = ['blue', 'red', 'yellow', 'green', 'cyan', 'silver', 'purple', 'saddlebrown', 'orange', 'pink']
        for i in range(4):
            plt.scatter(df_train_data_a_tsne.loc[i][0], df_train_data_a_tsne.loc[i][1], color=colors[i], marker='.')
        plt.title('labeled_train_data_a_tsne')
        # plt.show()

    if args.dataset_name == 'Criteo':
        labeled_trainloader, unlabeled_trainloader, test_loader, train_complete_trainloader = zip_
    elif args.dataset_name in ['CIFAR10', 'CIFAR100', 'CINIC10L', 'TinyImageNet']:
        if args.dataset_name == 'CINIC10L':
            mean, std = [0.47889522, 0.47227842, 0.43047404], [0.24205776, 0.23828046, 0.25874835]
        elif args.dataset_name == 'TinyImageNet':
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        else:
            mean, std = None, None
        on_gpu = (args.dataset_name != 'TinyImageNet')
        dataset_bs = args.batch_size * 10
        labeled_trainloader = FastGpuSslLoader(
            train_labeled_set.data, train_labeled_set.targets, batch_size=args.batch_size,
            shuffle=True, drop_last=True, indices=getattr(train_labeled_set, 'indices', None),
            mean=mean, std=std, resident_on_gpu=on_gpu)
        unlabeled_trainloader = FastGpuSslLoader(
            train_unlabeled_set.data, train_unlabeled_set.targets, batch_size=args.batch_size,
            shuffle=True, drop_last=True, indices=getattr(train_unlabeled_set, 'indices', None),
            mean=mean, std=std, resident_on_gpu=on_gpu)
        test_loader = FastGpuSslLoader(
            test_set.data, test_set.targets, batch_size=dataset_bs,
            shuffle=False, drop_last=False, indices=getattr(test_set, 'indices', None),
            mean=mean, std=std, resident_on_gpu=on_gpu)
        train_complete_trainloader = FastGpuSslLoader(
            train_complete_dataset.data, train_complete_dataset.targets, batch_size=dataset_bs,
            shuffle=True, drop_last=True, indices=getattr(train_complete_dataset, 'indices', None),
            mean=mean, std=std, resident_on_gpu=on_gpu)
    else:
        labeled_trainloader = data.DataLoader(train_labeled_set, batch_size=args.batch_size, shuffle=True,
                                              num_workers=0, pin_memory=True,
                                              drop_last=True)
        unlabeled_trainloader = data.DataLoader(train_unlabeled_set, batch_size=args.batch_size, shuffle=True,
                                                num_workers=0, pin_memory=True, drop_last=True)
        dataset_bs = args.batch_size * 10
        test_loader = data.DataLoader(test_set, batch_size=dataset_bs, shuffle=False, num_workers=0, pin_memory=True)
        train_complete_trainloader = data.DataLoader(train_complete_dataset, batch_size=dataset_bs, shuffle=True,
                                                     num_workers=0, pin_memory=True, drop_last=True)

    # Model
    print("==> creating bottom model plus")

    def create_model(ema=False, size_bottom_out=10, num_classes=10):
        model = models.BottomModelPlus(size_bottom_out, num_classes,
                                       num_layer=args.num_layer,
                                       activation_func_type=args.activation_func_type,
                                       use_bn=args.use_bn)
        model = model.cuda()

        if ema:
            for param in model.parameters():
                param.detach_()

        return model

    model = create_model(ema=False, size_bottom_out=size_bottom_out, num_classes=num_classes)
    ema_model = create_model(ema=True, size_bottom_out=size_bottom_out, num_classes=num_classes)

    cudnn.benchmark = True
    # print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))

    train_criterion = SemiLoss()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    ema_optimizer = WeightEMA(model, ema_model, alpha=args.ema_decay)

    # Resume
    if args.resume:
        # Load checkpoint.
        print('==> Resuming from checkpoint..')
        assert os.path.isfile(args.resume), 'Error: no checkpoint directory found!'
        if args.out:
            args.out = os.path.dirname(args.resume)
        checkpoint = torch.load(args.resume, pickle_module=dill, weights_only=False)

        if isinstance(checkpoint, dict) and 'malicious_bottom_model_a_state_dict' in checkpoint:
            from models import model_sets
            bottom_a = model_sets.BottomModel(dataset_name=args.dataset_name).get_model(
                half=args.half, is_adversary=True
            ).cuda()
            bottom_a.load_state_dict(checkpoint['malicious_bottom_model_a_state_dict'])
            print("checkpoint (state_dict):", bottom_a)
            model.bottom_model = copy.deepcopy(bottom_a)
            ema_model.bottom_model = copy.deepcopy(bottom_a)
        elif args.dataset_name == "BC_IDC" or args.dataset_name == "covid":
            model.bottom_model = copy.deepcopy(checkpoint.bottom_models[0])
            ema_model.bottom_model = copy.deepcopy(checkpoint.bottom_models[0])
        else:
            print("checkpoint:", checkpoint.malicious_bottom_model_a)
            model.bottom_model = copy.deepcopy(checkpoint.malicious_bottom_model_a)
            ema_model.bottom_model = copy.deepcopy(checkpoint.malicious_bottom_model_a)
        # model.fc.apply(weights_init_ones)
        # ema_model.fc.apply(weights_init_ones)

    if args.dataset_name == 'Criteo':
        for param in model.bottom_model.parameters():
            param.requires_grad = False

    test_accs = []
    best_train_topk = 0.0
    best_test_acc = 0.0
    best_test_topk = 0.0
    print("---Label inference on complete training dataset:")
    # _, train_acc, _ = validate(train_complete_trainloader, ema_model, criterion, epoch=0,
    #                         use_cuda=torch.cuda.is_available(), mode='Train Stats',
    #                         num_classes=num_classes, clip_function=clip_function)
    # Train and test
    for epoch in range(args.epochs):
        print('\nEpoch: [%d | %d] LR: %f' % (epoch + 1, args.epochs, state['lr']))

        train_loss, train_loss_x, train_loss_u = train(labeled_trainloader, unlabeled_trainloader, model, optimizer,
                                                       ema_optimizer, train_criterion, epoch, use_cuda,
                                                       clip_function, num_classes)
        print("---Label inference on complete training dataset:")
        _, train_acc, train_topk = validate(train_complete_trainloader, ema_model, criterion, epoch, use_cuda, mode='Train Stats',
                                            num_classes=num_classes, clip_function=clip_function)
        print("\n---Label inference on testing dataset:")
        test_loss, test_acc, test_topk = validate(test_loader, ema_model, criterion, epoch, use_cuda, mode='Test Stats',
                                                  num_classes=num_classes, clip_function=clip_function)

        # save model
        is_best = train_acc > best_acc
        if is_best:
            best_acc = train_acc
            best_train_topk = train_topk
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_test_topk = test_topk
        if args.out:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'ema_state_dict': ema_model.state_dict(),
                'train_acc': train_acc,
                'best_acc': best_acc,
                'optimizer': optimizer.state_dict(),
            }, is_best)
        test_accs.append(test_acc)

    print('Best top 1 accuracy:')
    print(best_acc)
    print(f'Summary -> Train Best Top-1: {best_acc:.4f} (Top-{args.k}: {best_train_topk:.4f}) | Test Best Top-1: {best_test_acc:.4f} (Top-{args.k}: {best_test_topk:.4f})')


def train(labeled_trainloader, unlabeled_trainloader, model, optimizer, ema_optimizer, criterion, epoch, use_cuda,
          clip_function, num_classes):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()
    ws = AverageMeter()
    end = time.time()

    labeled_train_iter = iter(labeled_trainloader)
    unlabeled_train_iter = iter(unlabeled_trainloader)

    model.train()

    for batch_idx in range(args.val_iteration):
        if args.dataset_name == 'Criteo':
            if batch_idx == 1000 - args.n_labeled:
                break
            inputs_x, targets_x = labeled_trainloader[batch_idx % len(labeled_trainloader)]
            inputs_u, _ = unlabeled_trainloader[batch_idx % len(unlabeled_trainloader)]
        else:
            try:
                inputs_x, targets_x = next(labeled_train_iter)
                # inputs_x, targets_x = labeled_trainloader.dataset[batch_idx]
            except StopIteration:
                labeled_train_iter = iter(labeled_trainloader)
                inputs_x, targets_x = next(labeled_train_iter)
            try:
                inputs_u, _ = next(unlabeled_train_iter)
            except StopIteration:
                unlabeled_train_iter = iter(unlabeled_trainloader)
                inputs_u, _ = next(unlabeled_train_iter)

        # measure data loading time
        data_time.update(time.time() - end)

        # in vertical federated learning scenario, attacker(party A) only has part of features, i.e. half of the img.
        inputs_x = clip_function(inputs_x, args.half)
        inputs_u = clip_function(inputs_u, args.half)
        inputs_x = inputs_x.type(torch.float)
        inputs_u = inputs_u.type(torch.float)

        batch_size = inputs_x.size(0)

        # Transform label to one-hot
        targets_x = targets_x.view(-1, 1).type(torch.long)
        targets_x = torch.zeros(batch_size, num_classes, device=targets_x.device).scatter_(1, targets_x, 1)

        if use_cuda:
            inputs_x, targets_x = inputs_x.cuda(), targets_x.cuda(non_blocking=True)
            inputs_u = inputs_u.cuda()

        with torch.no_grad():
            targets_x.view(-1, 1).type(torch.long)  # compute guessed labels of unlabel samples
            outputs_u = model(inputs_u)
            p = torch.softmax(outputs_u, dim=1)
            pt = p ** (1 / args.T)
            targets_u = pt / pt.sum(dim=1, keepdim=True)
            targets_u = targets_u.detach()

        # mixup
        all_inputs = torch.cat([inputs_x, inputs_u], dim=0)
        all_targets = torch.cat([targets_x, targets_u], dim=0)

        l = np.random.beta(args.alpha, args.alpha)

        l = max(l, 1 - l)

        idx = torch.randperm(all_inputs.size(0))

        input_a, input_b = all_inputs, all_inputs[idx]
        target_a, target_b = all_targets, all_targets[idx]

        mixed_input = l * input_a + (1 - l) * input_b
        mixed_target = l * target_a + (1 - l) * target_b

        # interleave labeled and unlabeled samples between batches to get correct batch norm calculation
        mixed_input = list(torch.split(mixed_input, batch_size))
        mixed_input = interleave(mixed_input, batch_size)

        logits = [model(mixed_input[0])]
        for input in mixed_input[1:]:
            logits.append(model(input))

        # put interleaved samples back
        logits = interleave(logits, batch_size)
        logits_x = logits[0]
        logits_u = torch.cat(logits[1:], dim=0)

        Lx, Lu, w = criterion(logits_x, mixed_target[:batch_size], logits_u, mixed_target[batch_size:],
                              epoch + batch_idx / args.val_iteration)

        loss = Lx + w * Lu

        # record loss
        losses.update(loss.item(), inputs_x.size(0))
        losses_x.update(Lx.item(), inputs_x.size(0))
        losses_u.update(Lu.item(), inputs_x.size(0))
        ws.update(w, inputs_x.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        # print('one batch training done')
        if batch_idx % 250 == 0:
            print("batch_idx:", batch_idx, " loss:", losses.avg)
    return losses.avg, losses_x.avg, losses_u.avg


def validate(valloader, model, criterion, epoch, use_cuda, mode, num_classes, clip_function):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    topk = AverageMeter()
    precision = AverageMeter()
    recall = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(valloader):
            # in vertical federated learning scenario, attacker(party A) only has part of features, i.e. half of the img
            inputs = clip_function(inputs, args.half)

            # measure data loading time
            data_time.update(time.time() - end)

            if use_cuda:
                inputs, targets = inputs.cuda(), targets.cuda(non_blocking=True)
            # compute output
            inputs = inputs.type(torch.float)
            outputs = model(inputs)
            targets = targets.type(torch.long)
            loss = criterion(outputs, targets)

            # measure accuracy and record loss
            prec1, preck = accuracy(outputs, targets, topk=(1, args.k))
            if num_classes == 2:
                prec, rec = precision_recall(outputs, targets)
                precision.update(prec, inputs.size(0))
                recall.update(rec, inputs.size(0))
                # print("batch_id", batch_idx, end='')
                # print(" precision", precision.avg, end='')
                # print(", recall", recall.avg, end='')
                # print("  F1", 2 * (precision.avg * recall.avg) / (precision.avg + recall.avg))

            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1.item(), inputs.size(0))
            topk.update(preck.item(), inputs.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            # print('one batch done')
    print("Dataset Overall Statistics:")
    if num_classes == 2:
        print("  precision", precision.avg, end='')
        print("  recall", recall.avg, end='')
        if (precision.avg + recall.avg) != 0:
            print("  F1", 2 * (precision.avg * recall.avg) / (precision.avg + recall.avg), end='')
        else:
            print(f"F1:0")
    print("top 1 accuracy:{}, top {} accuracy:{}".format(top1.avg, args.k, topk.avg))
    return losses.avg, top1.avg, topk.avg


def save_checkpoint(state, is_best, checkpoint=args.out, filename=None):
    if filename is None:
        filename = f'{args.dataset_name}_pid{os.getpid()}_mc_checkpoint.pth'
    filepath = os.path.join(checkpoint, filename)
    torch.save(state, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, f'{args.dataset_name}_pid{os.getpid()}_mc_best.pth'))


def linear_rampup(current, rampup_length=args.epochs):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current / rampup_length, 0.0, 1.0)
        return float(current)


class SemiLoss(object):
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch):
        probs_u = torch.softmax(outputs_u, dim=1)

        Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((probs_u - targets_u) ** 2)

        return Lx, Lu, args.lambda_u * linear_rampup(epoch)


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        self.wd = 0.02 * args.lr

        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            ema_param = ema_param.type(torch.float)
            ema_param.mul_(self.alpha)
            ema_param.add_(param * one_minus_alpha)
            # customized weight decay
            param = param.type(torch.float)
            param.mul_(1 - self.wd)


def interleave_offsets(batch, nu):
    groups = [batch // (nu + 1)] * (nu + 1)
    for x in range(batch - sum(groups)):
        groups[-x - 1] += 1
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + g)
    assert offsets[-1] == batch
    return offsets


def interleave(xy, batch):
    nu = len(xy) - 1
    offsets = interleave_offsets(batch, nu)
    xy = [[v[offsets[p]:offsets[p + 1]] for p in range(nu + 1)] for v in xy]
    for i in range(1, nu + 1):
        xy[0][i], xy[i][i] = xy[i][i], xy[0][i]
    return [torch.cat(v, dim=0) for v in xy]


if __name__ == '__main__':
    if args.print_to_txt == 0:
        main()
    else:
        inference_head_setting_str = f'_layer={args.num_layer}' \
                                     f'_func={args.activation_func_type}' \
                                     f'_bn={args.use_bn}' \
                                     f'_nlabeled={args.n_labeled}'
        txt_name = 'model_completion_' + args.resume_name + inference_head_setting_str + '.txt'
        savedStdout = sys.stdout
        with open(args.resume_dir + f'{args.dataset_name}_saved_models/' + txt_name, 'w+') as file:
            sys.stdout = file
            main()
            sys.stdout = savedStdout
        print('Results saved to txt!')
