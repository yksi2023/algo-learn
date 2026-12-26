"""Forward and backward passes for bias-free networks."""


def forward(weights, x, activation):
    layers = [x]
    for weight in weights[:-1]:
        hidden = layers[-1] @ weight.mT
        layers.append(hidden.relu() if activation == "relu" else hidden)
    return layers + [layers[-1] @ weights[-1].mT]


def gradients(weights, x, y, activation):
    """One gradient per mini-batch, with an optional leading evaluation-batch axis."""
    layers = forward(weights, x, activation)
    error = (2 / x.shape[-2]) * (layers[-1] - y)
    grads = []
    for i in reversed(range(len(weights))):
        grads.append(error.mT @ layers[i])
        if i:
            error = error @ weights[i]
            if activation == "relu":
                error *= layers[i] > 0
    return layers[-1], grads[::-1]
