from typing import Tuple

from .tensor import Tensor
from .tensor_functions import Function, rand
from . import operators
from .autodiff import Context
from .fast_ops import FastOps


# List of functions in this file:
# - avgpool2d: Tiled average pooling 2D
# - argmax: Compute the argmax as a 1-hot tensor
# - Max: New Function for max operator
# - max: Apply max reduction
# - softmax: Compute the softmax as a tensor
# - logsoftmax: Compute the log of the softmax as a tensor - See https://en.wikipedia.org/wiki/LogSumExp#log-sum-exp_trick_for_log-domain_calculations
# - maxpool2d: Tiled max pooling 2D
# - dropout: Dropout positions based on random noise, include an argument to turn off


def tile(input: Tensor, kernel: Tuple[int, int]) -> Tuple[Tensor, int, int]:
    """Reshape an image tensor for 2D pooling

    Args:
    ----
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
    -------
        Tensor of size batch x channel x new_height x new_width x (kernel_height * kernel_width) as well as the new_height and new_width value.

    """
    batch, channel, height, width = input.shape
    kh, kw = kernel
    assert height % kh == 0
    assert width % kw == 0
    # TODO: Implement for Task 4.3.
    new_height = height // kh
    new_width = width // kw
    input = input.contiguous()  # make sure stride is contiguous for view
    tiles = (
        input.view(batch, channel, new_height, kh, new_width, kw)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .view(batch, channel, new_height, new_width, kh * kw)
    )
    # permute()make kh and kw is next to each other for flatten
    # .contiguous()make sure stride is contiguous for view after permute
    return tiles, new_height, new_width


def avgpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    """Tiled average pooling 2D

    Args:
    ----
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
    -------
        Pooled tensor

    """
    # TODO: Implement for Task 4.3.
    tiles, new_height, new_width = tile(input, kernel)
    return (
        tiles.mean(dim=4)
        .contiguous()
        .view(input.shape[0], input.shape[1], new_height, new_width)
    )


max_reduce = FastOps.reduce(operators.max, -1e9)


class Max(Function):
    @staticmethod
    def forward(ctx: Context, a: Tensor, dim: Tensor) -> Tensor:
        """Forward of max should be max reduction"""
        # TODO: Implement for Task 4.4.
        # dim already knows which is the reduced dim
        ctx.save_for_backward(a, dim)
        return max_reduce(
            a, int(dim.item())
        )  # only keep the max based on dim, and a.shape[dim]=1
        # original: shape=(2,3)
        # after:dim=1 → shape=(2,1) keep the max
        # dim=0 → shape=(1,3)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        """Backward of max should be argmax (see argmax function)"""
        # TODO: Implement for Task 4.4.
        a, dim = ctx.saved_values
        return grad_output * argmax(a, dim), 0.0  # return gradient for input and dim


def max(input: Tensor, dim: int) -> Tensor:
    """Apply max reduction over a dimension"""
    # TODO: Implement for Task 4.4.
    return Max.apply(
        input, input._ensure_tensor(dim)
    )  # use apply to call forward( for function)


def argmax(input: Tensor, dim: int) -> Tensor:
    """Compute the argmax as a 1-hot tensor"""
    # TODO: Implement for Task 4.4.
    return (
        input == max(input, dim)
    )  # broadcast max_reduce to fit the shape of input;return bool and turn into 1-hot tensor


def softmax(input: Tensor, dim: int) -> Tensor:
    """Compute the softmax as a tensor"""
    # TODO: Implement for Task 4.4.
    # softmax(x)=exp(x - max(x)) / sum(exp(x - max(x)))
    max_val = max(input, dim)
    exp_val = (input - max_val).exp()
    return exp_val / exp_val.sum(dim)


def logsoftmax(input: Tensor, dim: int) -> Tensor:
    """Compute the log of the softmax as a tensor
    See https://en.wikipedia.org/wiki/LogSumExp#log-sum-exp_trick_for_log-domain_calculations
    """
    # TODO: Implement for Task 4.4.
    max_vals = max(input, dim)
    logsumexp = (input - max_vals).exp().sum(dim).log()
    return input - max_vals - logsumexp


def maxpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    """Tiled max pooling 2D

    Args:
    ----
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
    -------
        Pooled tensor

    """
    # TODO: Implement for Task 4.4.
    tiles, new_height, new_width = tile(input, kernel)
    return max(tiles, -1).view(input.shape[0], input.shape[1], new_height, new_width)


def dropout(input: Tensor, rate: float, ignore: bool = False) -> Tensor:
    """Dropout positions based on random noise

    Args:
    ----
        input: input tensor
        rate: probability [0, 1) of dropping out each position
        ignore: skip dropout, i.e. do nothing at all

    Returns:
    -------
        tensor with random positions dropped out

    """
    # TODO: Implement for Task 4.4.

    if ignore or rate == 0:
        return input
    if rate == 1:
        return input * 0
    a = rand(input.shape) > rate  # return True or False
    return input * a / (1 - rate)
