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
                 weight_decay=0, nesterov=False, gamma_lr_scale_up=1.0, min_grad_to_process=1e-4):

        self.last_parameters_grads = []
        self.gamma_lr_scale_up = gamma_lr_scale_up
        self.min_grad_to_process = min_grad_to_process
        self.min_ratio = 1.0
        self.max_ratio = 5.0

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

    def step(self, closure=None):

        loss = None
        if closure is not None:
            loss = closure()

        id_group = 0
        if len(self.last_parameters_grads) < len(self.param_groups):
            for i in range(len(self.param_groups)):
                self.last_parameters_grads.append([])

        for group in self.param_groups:

            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']

            start = time()
            id_parameter = 0

            for p in group['params']:
                if p.grad is None:
                    continue

                if weight_decay != 0:
                    p.grad.data.add_(weight_decay, p.data)
                if momentum != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(p.grad.data).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(1 - dampening, p.grad.data)
                    if nesterov:
                        p.grad.data = p.grad.data.add(momentum, buf)
                    else:
                        p.grad.data = buf

                # Keep the unscaled update direction for the next batch. If we
                # store the maliciously scaled gradient here, the scaling ratio
                # compares against an already amplified value and can compound.
                current_parameter_grad = p.grad.detach().clone()
                # p.grad may alias the SGD momentum buffer after the momentum
                # update above. Apply the malicious multiplier to a separate
                # update tensor so that it does not corrupt that buffer.
                update_grad = current_parameter_grad.clone()
                if not near_minimum:
                    if len(self.last_parameters_grads[id_group]) <= id_parameter:
                        self.last_parameters_grads[id_group].append(current_parameter_grad)
                    else:
                        last_parameter_grad = self.last_parameters_grads[id_group][id_parameter]
                        eps = 1e-7
                        safe_last_parameter_grad = torch.where(
                            last_parameter_grad.abs() < eps,
                            torch.where(last_parameter_grad < 0,
                                        -torch.full_like(last_parameter_grad, eps),
                                        torch.full_like(last_parameter_grad, eps)),
                            last_parameter_grad,
                        )
                        ratio_grad_scale_up = 1.0 + self.gamma_lr_scale_up * (
                            current_parameter_grad / safe_last_parameter_grad
                        )
                        ratio_grad_scale_up = torch.nan_to_num(
                            ratio_grad_scale_up,
                            nan=self.min_ratio,
                            posinf=self.max_ratio,
                            neginf=self.min_ratio,
                        )
                        ratio_grad_scale_up = torch.clamp(ratio_grad_scale_up, self.min_ratio, self.max_ratio)
                        update_grad.mul_(ratio_grad_scale_up)
                        self.last_parameters_grads[id_group][id_parameter] = current_parameter_grad
                end = time()
                if near_minimum:
                    if len(self.last_parameters_grads[id_group]) <= id_parameter:
                        self.last_parameters_grads[id_group].append(current_parameter_grad)
                    else:
                        self.last_parameters_grads[id_group][id_parameter] = current_parameter_grad

                p.data.add_(-group['lr'], update_grad)

                id_parameter += 1
            id_group += 1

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
                    d_p.add_(weight_decay, p.data)
                if momentum != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(1 - dampening, d_p)
                    if nesterov:
                        d_p = d_p.add(momentum, buf)
                    else:
                        d_p = buf

                # sign SGD only uses sign of gradient to update model
                torch.sign(d_p, out=d_p)
                p.data.add_(-group['lr'], d_p)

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
                    d_p.add_(weight_decay, p.data)
                if momentum != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(1 - dampening, d_p)
                    if nesterov:
                        d_p = d_p.add(momentum, buf)
                    else:
                        d_p = buf

                torch.sign(d_p, out=d_p)
                p.data.add_(-group['lr'], d_p)

        return loss
