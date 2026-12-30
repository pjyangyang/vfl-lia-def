from torch.optim.optimizer import Optimizer
import torch
import matplotlib.pyplot as plt
from time import time

last_whole_model_params_list = []
new_whole_model_params_list = []
batch_cos_list = []
near_minimum = False


class MaliciousSGD(Optimizer):

    def __init__(self, params, lr=1e-2, momentum=0, dampening=0,
                 weight_decay=0, nesterov=False, gamma_lr_scale_up=1.0, min_grad_to_process=1e-4,
                 min_ratio=1.0, max_ratio=5.0):

        self.last_parameters_grads = []
        self.gamma_lr_scale_up = gamma_lr_scale_up
        self.min_grad_to_process = min_grad_to_process
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

        self.certain_grad_ratios = torch.tensor([])

        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                        weight_decay=weight_decay, nesterov=nesterov)
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super(MaliciousSGD, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(MaliciousSGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if len(self.last_parameters_grads) < len(self.param_groups):
            for _ in range(len(self.param_groups) - len(self.last_parameters_grads)):
                self.last_parameters_grads.append(None)

        for id_group, group in enumerate(self.param_groups):

            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            lr = group['lr']

            params = []
            grads = []
            for p in group['params']:
                if p.grad is not None:
                    params.append(p)
                    grads.append(p.grad)
            if not params:
                continue

            if momentum != 0:
                bufs = []
                upd_bufs = []
                upd_grads = []
                for p, g in zip(params, grads):
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = g.clone()
                    else:
                        buf = param_state['momentum_buffer']
                        upd_bufs.append(buf)
                        upd_grads.append(g)
                    bufs.append(buf)
                if upd_bufs:
                    torch._foreach_mul_(upd_bufs, momentum)
                    torch._foreach_add_(upd_bufs, upd_grads, alpha=1 - dampening)

                if nesterov:
                    d_ps = torch._foreach_add(grads, bufs, alpha=momentum)
                else:
                    d_ps = bufs
            else:
                d_ps = grads

            # Flatten task-only gradients across parameters for vectorized adaptive scaling.
            # Weight decay is applied AFTER scaling so weak gradients under soft-label
            # defenses cannot cause MaliciousSGD to amplify weight decay and collapse bm_a.
            sizes = [t.numel() for t in d_ps]
            shapes = [t.shape for t in d_ps]
            flat_cur = torch.cat([t.reshape(-1) for t in d_ps])

            if not near_minimum:
                last_flat = self.last_parameters_grads[id_group]
                if last_flat is not None and last_flat.shape == flat_cur.shape:
                    denom = torch.where(last_flat >= 0, last_flat + 1e-7, last_flat - 1e-7)
                    ratio = 1.0 + self.gamma_lr_scale_up * (flat_cur / denom)
                    ratio = torch.nan_to_num(ratio, nan=1.0, posinf=self.max_ratio, neginf=self.min_ratio)
                    ratio = torch.clamp(ratio, self.min_ratio, self.max_ratio)
                    if self.min_grad_to_process > 0:
                        small_mask = last_flat.abs() < self.min_grad_to_process
                        ratio = torch.where(small_mask, torch.ones_like(ratio), ratio)
                    flat_cur.mul_(ratio)

            self.last_parameters_grads[id_group] = flat_cur
            scaled_views = [t.view(s) for t, s in zip(flat_cur.split(sizes), shapes)]
            if weight_decay != 0:
                torch._foreach_add_(scaled_views, params, alpha=weight_decay)
            torch._foreach_add_(params, scaled_views, alpha=-lr)

        return loss


class MaliciousSignSGD(Optimizer):

    def __init__(self, params, lr=1e-2, momentum=0, dampening=0,
                 weight_decay=0, nesterov=False, gamma_lr_scale_up=1.0, min_grad_to_process=1e-4):

        self.last_parameters_grads = []
        self.gamma_lr_scale_up = gamma_lr_scale_up
        self.min_grad_to_process = min_grad_to_process

        self.certain_grad_ratios = []

        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                        weight_decay=weight_decay, nesterov=nesterov)
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super(MaliciousSignSGD, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(MaliciousSignSGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']

            # Indicate which module's paras we are processing
            id_parameter = 0

            for p in group['params']:
                if p.grad is None:
                    continue
                if len(self.last_parameters_grads) <= id_parameter:
                    self.last_parameters_grads.append(p.grad.clone().detach().numpy())
                else:
                    last_parameter_grad = self.last_parameters_grads[id_parameter]
                    current_parameter_grad = p.grad.clone().detach().numpy()
                    ratio_grad_scale_up = 1.0 + self.gamma_lr_scale_up * (current_parameter_grad / (last_parameter_grad + 1e-7))
                    grad_shape = current_parameter_grad.shape
                    last_parameter_grad = last_parameter_grad.flatten()
                    grad_length = len(last_parameter_grad)
                    ratio_grad_scale_up = ratio_grad_scale_up.flatten()
                    for i in range(grad_length):
                        if abs(last_parameter_grad[i]) < self.min_grad_to_process:
                            ratio_grad_scale_up[i] = 1.0
                        ratio_grad_scale_up[i] = max(ratio_grad_scale_up[i], 1.0)
                        ratio_grad_scale_up[i] = min(ratio_grad_scale_up[i], 5.0)
                    ratio_grad_scale_up = ratio_grad_scale_up.reshape(grad_shape)

                    self.last_parameters_grads[id_parameter] = current_parameter_grad

                    p.grad = p.grad.mul(torch.tensor(ratio_grad_scale_up))

                id_parameter += 1

                d_p = p.grad.data
                if weight_decay != 0:
                    d_p.add_(p.data, alpha=weight_decay)
                if momentum != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf

                # sign SGD only uses sign of gradient to update model
                torch.sign(d_p, out=d_p)
                p.data.add_(d_p, alpha=-group['lr'])

        return loss


class SignSGD(Optimizer):

    def __init__(self, params, lr=1e-2, momentum=0, dampening=0,
                 weight_decay=0, nesterov=False):

        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                        weight_decay=weight_decay, nesterov=nesterov)
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super(SignSGD, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(SignSGD, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']

            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if weight_decay != 0:
                    d_p.add_(p.data, alpha=weight_decay)
                if momentum != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf

                torch.sign(d_p, out=d_p)
                p.data.add_(d_p, alpha=-group['lr'])

        return loss
