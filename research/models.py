"""Small CPU decoders with a common validation and refit contract."""
import numpy as np
from model import TCN


class Network:
    def __init__(self, name, shape, seed):
        rng = np.random.default_rng(seed)
        bins, units = shape
        if name.startswith("mlp"):
            width = 19 if name == "mlp" else 9
            self.spec = [(bins, 1, units, width)]
        elif name == "undilated_wide":
            self.spec = [(3, 1, units, 28), (5, 1, 28, 28)]
        elif name == "undilated":
            self.spec = [(3, 1, units, 27), (3, 1, 27, 27), (3, 1, 27, 27)]
        else:
            width = 16 if name == "tcn_small" else 32
            self.spec = [(3, 1, units, width), (3, 2, width, width)]
        if name.startswith("tcn"):
            self.p = list(TCN(seed, width, units).p.values())
        else:
            self.p = []
            for kernel, _, inputs, outputs in self.spec:
                self.p.extend([rng.normal(0, np.sqrt(2 / (kernel * inputs)),
                                          (kernel, inputs, outputs)), np.zeros(outputs)])
            self.p.extend([rng.normal(0, 0.1, (self.spec[-1][-1], 2)), np.zeros(2)])

    def forward(self, x):
        cache = []
        for i, (kernel, dilation, _, _) in enumerate(self.spec):
            weights, bias = self.p[2*i:2*i+2]
            length = x.shape[1] - (kernel - 1) * dilation
            z = sum(x[:, k*dilation:k*dilation+length] @ weights[k]
                    for k in range(kernel)) + bias
            cache.append((x, z > 0))
            x = np.maximum(z, 0)
        h = x[:, 0]
        return h @ self.p[-2] + self.p[-1], h, cache

    def gradient(self, x, y):
        prediction, h, cache = self.forward(x)
        delta = (prediction - y) / len(y)
        gradients = [h.T @ delta, delta.sum(0)]
        delta = (delta @ self.p[-2].T)[:, None]
        for i in reversed(range(len(self.spec))):
            previous, mask = cache[i]
            delta = delta * mask
            weights = self.p[2*i]
            kernel, dilation, _, _ = self.spec[i]
            length = delta.shape[1]
            back = np.zeros_like(previous)
            weight_grad = []
            flat_delta = delta.reshape(-1, delta.shape[-1])
            for k in range(kernel):
                segment = slice(k*dilation, k*dilation+length)
                inputs = previous[:, segment].reshape(-1, previous.shape[-1])
                weight_grad.append(inputs.T @ flat_delta)
                if i:
                    back[:, segment] += delta @ weights[k].T
            gradients[:0] = [np.stack(weight_grad), delta.sum((0, 1))]
            delta = back
        return gradients

    def epochs(self, x, y, penalty, seed, count):
        rng = np.random.default_rng(seed)
        moment = [np.zeros_like(p) for p in self.p]
        variance = [np.zeros_like(p) for p in self.p]
        step = 0
        for epoch in range(1, count + 1):
            order = rng.permutation(len(y))
            for index in np.array_split(order, (len(y) + 127) // 128):
                gradients = self.gradient(x[index], y[index])
                for i in range(0, len(gradients), 2):
                    gradients[i] += penalty * self.p[i]
                scale = min(1, 5 / (sum(np.sum(g*g) for g in gradients)**0.5 + 1e-12))
                step += 1
                for i, gradient in enumerate(gradients):
                    g = gradient * scale
                    moment[i] = 0.9 * moment[i] + 0.1 * g
                    variance[i] = 0.999 * variance[i] + 0.001 * g*g
                    self.p[i] -= 0.001 * (moment[i] / (1 - 0.9**step)) / (
                        np.sqrt(variance[i] / (1 - 0.999**step)) + 1e-8)
            yield epoch


def design(x):
    return np.column_stack([x.reshape(len(x), -1), np.ones(len(x))])


def polynomial(x):
    return np.column_stack([np.ones(len(x)), x, x*x, x*x*x])


def linear_candidates(name, x, y, settings):
    a = design(x)
    gram, rhs = a.T @ a, a.T @ y
    identity = np.eye(a.shape[1])
    identity[-1, -1] = 0
    temporal = np.zeros_like(identity)
    if name == "smooth":
        bins, units = x.shape[1:]
        differences = np.diff(np.eye(bins), axis=0)
        temporal[:-1, :-1] = np.kron(differences.T @ differences, np.eye(units))
    for alpha in settings:
        weights = np.linalg.solve(gram + alpha * (identity + 10 * temporal), rhs)
        if name == "cascade":
            fit = a @ weights
            coefficients = [np.linalg.lstsq(polynomial(fit[:, j]), y[:, j], rcond=None)[0]
                            for j in range(y.shape[1])]

            def predict(z, weights=weights, coefficients=coefficients):
                linear = design(z) @ weights
                return np.column_stack([polynomial(linear[:, j]) @ coef
                                        for j, coef in enumerate(coefficients)])
        else:
            def predict(z, weights=weights):
                return design(z) @ weights

        yield predict, weights.size + (8 if name == "cascade" else 0)
