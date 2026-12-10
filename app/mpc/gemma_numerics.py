"""Fixed-point representation for the unchanged Gemma RMSNorm operator.

Loaded by the pinned MP-SPDZ compiler, not the application Python runtime.
External inputs, weights and activations retain f24/k48. Only RMSNorm's
workspace is widened; powers of two cancel inside the original expression.
"""
from Compiler.types import sfix, Matrix, regint
from Compiler import mpc_math
from Compiler import util
from Compiler.library import for_range, break_point, if_e, else_
import math


def gelu_multiply(values, up):
    """Original Gemma GELU-tanh gate, with unchanged operator ordering."""
    inner = math.sqrt(2 / math.pi) * (values + 0.044715 * values * values * values)
    return 0.5 * values * (1 + mpc_math.tanh(inner)) * up


def gelu_rows(gate, up, batch_rows=4):
    """Bounded vector batches of the same row-independent GELU expression."""
    rows, width = gate.sizes
    blocks, tail = divmod(rows, batch_rows)
    @for_range(blocks)
    def _(block):
        offset = block * batch_rows * width
        gate.assign_vector(gelu_multiply(gate.get_vector(offset, batch_rows * width),
                                        up.get_vector(offset, batch_rows * width)), offset)
        break_point('gelu-batch-ready')
    if tail:
        offset = blocks * batch_rows * width
        gate.assign_vector(gelu_multiply(gate.get_vector(offset, tail * width),
                                        up.get_vector(offset, tail * width)), offset)
        break_point('gelu-tail-ready')


def rms_normalize(values, width):
    if values.f != 24:
        raise ValueError("The validated RMSNorm representation requires f24 inputs")
    # Squared activations in the original checkpoint exceed the k48 range.
    wide = sfix._new(values.v, k=60, f=24)
    squares = wide * wide
    # The pinned sfix.sum() loses instance precision. Sum raw integers instead.
    # Reinterpret f24 raw values at f32: the squared sum is divided by 256.
    # Divide in this balanced format to keep FPDiv within the 128-bit ring.
    scaled_total = sfix._new(squares.v.sum(), k=61, f=32)
    scaled_variance = scaled_total / width
    # The epsilon has the same f24 encoding as the original operator. Keeping
    # its raw integer preserves it when rescaling; encoding eps/256 at f24
    # would silently turn it into zero.
    epsilon = sfix._new(sfix(1e-6).v, k=61, f=32)
    inverse = 1 / mpc_math.sqrt(scaled_variance + epsilon)
    # (values/16) / sqrt((variance+epsilon)/256) is the original RMSNorm.
    scaled_values = sfix._new(values.v << 4, k=61, f=32)
    normalized = scaled_values * inverse
    raw24 = normalized.v.round(61, 8, nearest=sfix.round_nearest, signed=True)
    return sfix._new(raw24, k=48, f=24)


def softmax_exp2(arguments):
    # The upstream default is undefined for very negative exponents.
    # The pinned sfix_cisc wrapper accepts optional arguments positionally.
    return mpc_math.exp2_fx(arguments, True)


def masked_softmax(scaled, diagonal, valid):
    """Original row expression; caller may omit only publicly invalid keys."""
    masked = valid.if_else(scaled, diagonal)
    maximum = util.tree_reduce(lambda a, b: (a > b).if_else(a, b),
                               [masked[i] for i in range(scaled.size)])
    arguments = (masked - maximum) * math.log2(math.e)
    values = softmax_exp2(arguments) * valid
    inverse = 1 / values.sum()
    return values * inverse


def attention_probabilities(scores, full, row_group=16):
    """Skip only keys invalid for every row in a public position group.

    Grouping bounds vector lengths at compile time without splitting a single
    row's reciprocal or adding data-dependent branches. QK/PV are unchanged.
    """
    sequence = scores.sizes[0]
    result = Matrix(sequence, sequence, sfix)

    def compute(is_full):
        for first in range(0, sequence, row_group):
            upper = min(sequence, first + row_group)
            lower = 0 if is_full else max(0, first + 1 - 512)
            @for_range(upper - first)
            def _(offset):
                row = first + offset
                scaled = scores[row].get_vector(lower, upper - lower) / 16
                diagonal = scores[row][row] / 16
                keys = regint.inc(upper - lower) + lower
                valid = (keys <= row) * (is_full + (1 - is_full) * (keys > row - 512))
                probabilities = masked_softmax(scaled, diagonal, valid)
                result[row].assign_all(0)
                result[row].assign_vector(probabilities, lower)
                break_point('public-window-softmax-row')

    @if_e(full)
    def _():
        compute(True)
    @else_
    def _():
        compute(False)
    return result
