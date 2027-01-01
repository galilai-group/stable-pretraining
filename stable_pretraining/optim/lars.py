# Copied from Pytorch Lightning Bolts
# (https://github.com/PyTorchLightning/lightning-bolts/blob/master/pl_bolts/optimizers/lars.py)

import torch
from torch.optim.optimizer import Optimizer, required

_FOREACH_TYPES = (torch.Tensor, torch.nn.Parameter)


class LARS(Optimizer):
    r"""Extends SGD in PyTorch with LARS scaling from the paper.

    Implementation based on `Large batch training of Convolutional Networks <https://arxiv.org/pdf/1708.03888.pdf>`_.

    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float): learning rate
        momentum (float, optional): momentum factor (default: 0)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        dampening (float, optional): dampening for momentum (default: 0)
        nesterov (bool, optional): enables Nesterov momentum (default: False)
        eta (float, optional): trust coefficient for computing LR (default: 0.001)
        eps (float, optional): eps for division denominator (default: 1e-8)

    Example:
        >>> model = torch.nn.Linear(10, 1)
        >>> input = torch.Tensor(10)
        >>> target = torch.Tensor([1.])
        >>> loss_fn = lambda input, target: (input - target) ** 2
        >>> #
        >>> optimizer = LARS(model.parameters(), lr=0.1, momentum=0.9)
        >>> optimizer.zero_grad()
        >>> loss_fn(model(input), target).backward()
        >>> optimizer.step()

    .. note::
        The application of momentum in the SGD part is modified according to
        the PyTorch standards. LARS scaling fits into the equation in the
        following fashion.

        .. math::

            \begin{aligned}
                g_{t+1} & = \text{lars\_lr} * (\beta * p_{t} + g_{t+1}), \\
                v_{t+1} & = \mu * v_{t} + g_{t+1}, \\
                p_{t+1} & = p_{t} - \text{lr} * v_{t+1},
            \end{aligned}

        where :math:`p`, :math:`g`, :math:`v`, :math:`\mu` and
        :math:`\beta` denote the parameters, gradient, velocity, momentum,
        and weight decay respectively. The :math:`\text{lars\_lr}` is
        defined by Eq. 6 in the paper. The Nesterov version is
        analogously modified.

    .. warning::
        Parameters with weight decay set to 0 will automatically be excluded from
        layer-wise LR scaling. This is to ensure consistency with papers like SimCLR
        and BYOL.
    """

    def __init__(
        self,
        params,
        lr=required,
        momentum=0,
        dampening=0,
        weight_decay=0,
        nesterov=False,
        eta=1e-3,
        eps=1e-8,
        clip_lr=False,
        exclude_bias_n_norm=False,
    ):
        if lr is not required and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            eta=eta,
            eps=eps,
            clip_lr=clip_lr,
            exclude_bias_n_norm=exclude_bias_n_norm,
        )
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)

        for group in self.param_groups:
            group.setdefault("nesterov", False)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            # Tensor subclasses (e.g. sharded DTensors) need the per-tensor loop.
            batches = {}
            single = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if type(p) in _FOREACH_TYPES and type(p.grad) in _FOREACH_TYPES:
                    batches.setdefault((p.device, p.dtype), []).append(p)
                else:
                    single.append(p)
            for params in batches.values():
                self._step_foreach(group, params)
            self._step_single(group, single)

        return loss

    def _step_foreach(self, group, params):
        """Update plain tensors of one device and dtype together.

        Same update as :meth:`_step_single`, with fewer and larger kernels, and
        without reading any value back from the device.
        """
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]
        d_ps = [p.grad for p in params]

        # lars scaling + weight decay part
        scaled = [
            i
            for i, p in enumerate(params)
            if weight_decay != 0 and (p.ndim != 1 or not group["exclude_bias_n_norm"])
        ]
        if scaled:
            weights = [params[i] for i in scaled]
            grads = [d_ps[i] for i in scaled]
            p_norm = torch.stack(torch._foreach_norm(weights))
            g_norm = torch.stack(torch._foreach_norm(grads))
            lars_lr = p_norm / (g_norm + p_norm * weight_decay + group["eps"])
            lars_lr *= group["eta"]
            if group["clip_lr"]:
                lars_lr = (lars_lr / group["lr"]).clamp(max=1)
            # A zero parameter takes the plain gradient step, a zero gradient none.
            lars_lr = torch.where(p_norm == 0, 1.0, lars_lr)
            lars_lr = torch.where(g_norm == 0, 0.0, lars_lr)
            updates = torch._foreach_add(grads, weights, alpha=weight_decay)
            torch._foreach_mul_(updates, list(lars_lr.unbind()))
            for i, update in zip(scaled, updates):
                d_ps[i] = update

        # sgd part
        if momentum != 0:
            seen = [
                i for i, p in enumerate(params) if "momentum_buffer" in self.state[p]
            ]
            if seen:
                bufs = [self.state[params[i]]["momentum_buffer"] for i in seen]
                torch._foreach_mul_(bufs, momentum)
                torch._foreach_add_(
                    bufs, [d_ps[i] for i in seen], alpha=1 - group["dampening"]
                )
            for p, d_p in zip(params, d_ps):
                if "momentum_buffer" not in self.state[p]:
                    self.state[p]["momentum_buffer"] = torch.clone(d_p).detach()
            bufs = [self.state[p]["momentum_buffer"] for p in params]
            if group["nesterov"]:
                d_ps = torch._foreach_add(d_ps, bufs, alpha=momentum)
            else:
                d_ps = bufs

        torch._foreach_add_(params, d_ps, alpha=-group["lr"])

    def _step_single(self, group, params):
        """Update parameters one at a time."""
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        nesterov = group["nesterov"]

        # exclude scaling for params with 0 weight decay
        for p in params:
            d_p = p.grad
            p_norm = torch.norm(p.data)
            g_norm = torch.norm(p.grad.data)

            # lars scaling + weight decay part
            if weight_decay != 0 and (p.ndim != 1 or not group["exclude_bias_n_norm"]):
                if p_norm != 0 and g_norm != 0:
                    lars_lr = p_norm / (g_norm + p_norm * weight_decay + group["eps"])
                    lars_lr *= group["eta"]

                    # clip lr
                    if group["clip_lr"]:
                        lars_lr = min(lars_lr / group["lr"], 1)

                    d_p = d_p.add(p, alpha=weight_decay)
                    d_p *= lars_lr

            # sgd part
            if momentum != 0:
                param_state = self.state[p]
                if "momentum_buffer" not in param_state:
                    buf = param_state["momentum_buffer"] = torch.clone(d_p).detach()
                else:
                    buf = param_state["momentum_buffer"]
                    buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                if nesterov:
                    d_p = d_p.add(buf, alpha=momentum)
                else:
                    d_p = buf

            p.add_(d_p, alpha=-group["lr"])
