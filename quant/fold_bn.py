"""Small utility to fold BatchNorm2d into Conv2d weights in a PyTorch model.
This is a best-effort helper for model surgery before export.
"""
import torch
import torch.nn as nn


def fold_conv_bn(conv, bn):
    # conv: nn.Conv2d, bn: nn.BatchNorm2d
    w = conv.weight
    if conv.bias is None:
        conv_bias = torch.zeros(w.size(0), device=w.device)
    else:
        conv_bias = conv.bias

    bn_weight = bn.weight
    bn_bias = bn.bias
    bn_mean = bn.running_mean
    bn_var = bn.running_var
    eps = bn.eps

    # scale and bias
    scale = bn_weight / torch.sqrt(bn_var + eps)
    w = w * scale.reshape([-1, 1, 1, 1])
    bias = bn_bias + (conv_bias - bn_mean) * scale
    conv.weight.data.copy_(w)
    conv.bias = nn.Parameter(bias)


def fold_bn_in_model(model):
    # naive traversal; only folds immediate Conv-BN pairs defined as attributes
    for name, module in list(model.named_children()):
        if isinstance(module, nn.Sequential):
            modules = list(module.children())
            new_modules = []
            i = 0
            while i < len(modules):
                if i + 1 < len(modules) and isinstance(modules[i], nn.Conv2d) and isinstance(modules[i+1], nn.BatchNorm2d):
                    fold_conv_bn(modules[i], modules[i+1])
                    new_modules.append(modules[i])
                    i += 2
                else:
                    new_modules.append(modules[i])
                    i += 1
            setattr(model, name, nn.Sequential(*new_modules))
        else:
            fold_bn_in_model(module)


if __name__ == "__main__":
    print("This module provides fold_bn_in_model(model) helper.")
