"""FP64 kernels for small linear layers with elementwise learning rates."""

import torch
import triton
import triton.language as tl


@triton.jit
def _propagate(X, W, Y, Out, B: tl.constexpr, H: tl.constexpr, K: tl.constexpr):
    # H is the padded row stride and K is the number of inputs to read.
    # One warp reuses each weight tile for two samples. The four separate
    # FP64 sums reduce register use, with a single reduction at the end.
    # Fused multiply-add and regrouping change only the rounding order.
    seed = tl.program_id(0)
    samples = tl.program_id(1) * 2 + tl.arange(0, 2)
    rows = (seed * B + samples) * H
    cols = tl.program_id(2) * 16 + tl.arange(0, 16)
    partial = tl.full((2, 4, 16), 0., tl.float64)
    for start in tl.static_range(0, K, 4):
        k = start + tl.arange(0, 4)
        x = tl.load(X + rows[:, None] + k[None, :], samples[:, None] < B, 0.)
        w = tl.load(W + seed * H * H + k[:, None] * H + cols[None, :])
        partial = tl.fma(x[:, :, None], w[None, :, :], partial)
    value = tl.sum(partial, axis=1)
    idx = rows[:, None] + cols[None, :]
    # Only the last forward pass receives targets. Store the loss gradient
    # there directly, so backpropagation needs no separate subtraction.
    if Y is not None:
        target = tl.load(Y + idx, samples[:, None] < B, 0.)
        value = (value - target) * (2.0 / B)
    tl.store(Out + idx, value, samples[:, None] < B)


@triton.jit
def _update(W, WT, Rate, X0, X, Error, ETA: tl.constexpr, B: tl.constexpr,
            H: tl.constexpr, BLOCK_B: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
            SEEDS: tl.constexpr, LAST: tl.constexpr):
    # One grid covers every (layer, seed) pair. Each program owns a disjoint
    # 16 x 16 weight tile. The contraction sums over samples only.
    pair = tl.program_id(0)
    # The first layer has only D input columns and the last has M output
    # rows. Skip entire padding tiles. In particular, never read errors
    # beyond the last output tile, which the forward pass leaves unwritten.
    if D < H:
        if (pair < SEEDS) & (tl.program_id(2) * 16 >= D):
            return
    if M < H:
        if (pair >= LAST) & (tl.program_id(1) * 16 >= M):
            return
    rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.program_id(2) * 16 + tl.arange(0, 16)
    b = tl.arange(0, BLOCK_B)
    sample = (pair * B + b) * H
    error = tl.load(Error + sample[None, :] + rows[:, None], b[None, :] < B, 0.)
    # Read the first layer directly from the prepared minibatch. All other
    # layers read the previous activations, with the same packed row stride.
    base = tl.where(pair < SEEDS, X0, X)
    x = tl.load(base + sample[:, None] + cols[None, :], b[:, None] < B, 0.)
    grad = tl.dot(error, x, out_dtype=tl.float64)
    idx = pair * H * H + rows[:, None] * H + cols[None, :]
    value = tl.load(W + idx) - ETA * tl.load(Rate + idx) * grad
    # Keep both layouts contiguous. This avoids a separate transpose at each
    # forward pass. Both arrays receive exactly the same updated entries.
    tl.store(W + idx, value)
    tl.store(WT + pair * H * H + cols[None, :] * H + rows[:, None], value)


def linear_step(weights, rates, batch, eta):
    """Pack layers once, then return the buffers and a single minibatch update."""
    depth, seeds = len(weights), len(weights[0])
    width = max(16, triton.next_power_of_2(max(max(w.shape[-2:]) for w in weights)))

    # Zero padding gives all layers a common stride. Padded entries have
    # zero rate and stay zero. Checkpoints expose only the original shapes.
    def pack(layers):
        packed = weights[0].new_zeros(depth, seeds, width, width)
        for dst, src in zip(packed, layers):
            dst[:, :src.shape[1], :src.shape[2]].copy_(src)
        return packed

    W, rate = pack(weights), pack(rates)
    WT = W.mT.contiguous()
    views = [a[:, :w.shape[1], :w.shape[2]] for a, w in zip(W, weights)]
    inputs = W.new_empty(depth, seeds, batch, width)
    errors = torch.empty_like(inputs)
    # Round partial tiles up so that non-multiple widths retain every entry.
    d = triton.cdiv(weights[0].shape[2], 16) * 16
    m = triton.cdiv(weights[-1].shape[1], 16) * 16
    propagate = _propagate[(seeds, triton.cdiv(batch, 2), width // 16)]
    output = _propagate[(seeds, triton.cdiv(batch, 2), m // 16)]
    update = _update[(depth * seeds, width // 16, width // 16)]

    def step(x, y):
        propagate(x, WT[0], None, inputs[1], batch, width, d, num_warps=1)
        for i in range(1, depth - 1):
            propagate(inputs[i], WT[i], None, inputs[i+1], batch, width, width, num_warps=1)
        output(inputs[-1], WT[-1], y, errors[-1], batch, width, width, num_warps=1)
        for i in range(depth - 1, 0, -1):
            k = m if i == depth - 1 else width
            propagate(errors[i], W[i], None, errors[i-1], batch, width, k, num_warps=1)
        # No weight changes until every backpropagated error is available.
        update(W, WT, rate, x, inputs, errors, eta, batch, width,
               max(16, triton.next_power_of_2(batch)), d, m, seeds, (depth - 1) * seeds,
               num_warps=1)

    return (W, WT), views, step
