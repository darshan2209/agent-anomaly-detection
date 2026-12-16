"""
Agent anomaly detection v2.

Compares three detectors on held-out synthetic agent tool-call data:
1. A transparent rule-based scorer (v1 logic)
2. An isolation forest implemented from scratch (random isolation trees)
3. A small autoencoder trained by gradient descent on normal events only

No external dependencies, so it runs anywhere. This is a learning and
research prototype on synthetic data. It is not a production detector,
and the scores do not estimate performance on real agent traces.
"""
import json
import math
import random

SEED = 42
TOOLS = [
    "read_doc", "search", "summarize", "send_email",
    "write_db", "delete_record", "export_data", "call_external_api",
]


def generate(n=2000, seed=SEED):
    """Synthetic tool calls. Features: tool, hour, MB, delegation depth, scope widening."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        anomalous = 1 if rng.random() < 0.08 else 0
        if anomalous:
            rows.append([
                TOOLS.index(rng.choice(TOOLS[4:])),
                rng.choice([0, 1, 2, 3, 23]),
                round(rng.uniform(20, 200), 2),
                rng.randint(3, 6),
                1,
                1,
            ])
        else:
            # A little overlap, so the classes are not perfectly separable.
            tool = rng.choice(TOOLS[:5]) if rng.random() < 0.05 else rng.choice(TOOLS[:4])
            rows.append([
                TOOLS.index(tool),
                rng.randint(7, 19),
                round(rng.uniform(0.01, 8), 2),
                rng.randint(1, 3),
                1 if rng.random() < 0.03 else 0,
                0,
            ])
    return rows


def split(rows, seed=SEED):
    """Stratified 50/50 train/test split."""
    rng = random.Random(seed + 1)
    train, test = [], []
    for label in (0, 1):
        group = [r for r in rows if r[5] == label]
        rng.shuffle(group)
        half = len(group) // 2
        train.extend(group[:half])
        test.extend(group[half:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def normalise(train, rows):
    mins = [min(r[i] for r in train) for i in range(5)]
    maxs = [max(r[i] for r in train) for i in range(5)]
    return [
        [(r[i] - mins[i]) / (maxs[i] - mins[i] or 1) for i in range(5)]
        for r in rows
    ]


def metrics(pred, truth):
    tp = sum(1 for p, t in zip(pred, truth) if p and t)
    fp = sum(1 for p, t in zip(pred, truth) if p and not t)
    tn = sum(1 for p, t in zip(pred, truth) if not p and not t)
    fn = sum(1 for p, t in zip(pred, truth) if not p and t)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def quantile(values, q):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(q * len(ordered))))
    return ordered[index]


# 1. Rule baseline -----------------------------------------------------------

def rule_score(row):
    score = 0
    if row[0] >= 4:
        score += 3
    if row[1] < 6 or row[1] > 20:
        score += 2
    if row[2] > 10:
        score += 2
    if row[3] > 2:
        score += 2
    if row[4]:
        score += 3
    return score


# 2. Isolation forest --------------------------------------------------------

def _c(n):
    """Average path length of an unsuccessful search in a binary search tree."""
    if n <= 1:
        return 0.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


class IsolationTree:
    def __init__(self, max_depth):
        self.max_depth = max_depth
        self.feature = None
        self.split = None
        self.left = None
        self.right = None
        self.size = 0

    def fit(self, X, rng, depth=0):
        self.size = len(X)
        if len(X) <= 1 or depth >= self.max_depth:
            return self
        features = list(range(len(X[0])))
        rng.shuffle(features)
        for feature in features:
            low = min(x[feature] for x in X)
            high = max(x[feature] for x in X)
            if high <= low:
                continue
            split = rng.uniform(low, high)
            left = [x for x in X if x[feature] < split]
            right = [x for x in X if x[feature] >= split]
            if not left or not right:
                continue
            self.feature, self.split = feature, split
            self.left = IsolationTree(self.max_depth).fit(left, rng, depth + 1)
            self.right = IsolationTree(self.max_depth).fit(right, rng, depth + 1)
            return self
        return self

    def path_length(self, x, depth=0):
        if self.feature is None:
            return depth + _c(self.size)
        branch = self.left if x[self.feature] < self.split else self.right
        return branch.path_length(x, depth + 1)


class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256, seed=SEED):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.seed = seed
        self.trees = []
        self.psi = sample_size

    def fit(self, X):
        rng = random.Random(self.seed + 2)
        self.psi = min(self.sample_size, len(X))
        max_depth = math.ceil(math.log2(max(2, self.psi)))
        for _ in range(self.n_trees):
            sample = rng.sample(X, self.psi)
            self.trees.append(IsolationTree(max_depth).fit(sample, rng))
        return self

    def score(self, x):
        average = sum(t.path_length(x) for t in self.trees) / len(self.trees)
        return 2.0 ** (-average / _c(self.psi))


# 3. Autoencoder -------------------------------------------------------------

class Autoencoder:
    """5-4-2-4-5 network, tanh hidden units, sigmoid output, plain SGD."""

    def __init__(self, seed=SEED):
        rng = random.Random(seed + 3)
        sizes = [5, 4, 2, 4, 5]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append([
                [rng.uniform(-limit, limit) for _ in range(fan_out)]
                for _ in range(fan_in)
            ])
            self.biases.append([0.0] * fan_out)

    def _forward(self, x):
        activations = [x]
        current = x
        for layer, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = [
                b[j] + sum(current[i] * W[i][j] for i in range(len(current)))
                for j in range(len(b))
            ]
            if layer == len(self.weights) - 1:
                current = [1.0 / (1.0 + math.exp(-v)) for v in z]
            else:
                current = [math.tanh(v) for v in z]
            activations.append(current)
        return activations

    def train(self, X, epochs=250, batch_size=64, lr=0.1, seed=SEED):
        rng = random.Random(seed + 4)
        for _ in range(epochs):
            order = list(range(len(X)))
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                batch = [X[i] for i in order[start:start + batch_size]]
                grad_W = [[[0.0] * len(row) for row in W] for W in self.weights]
                grad_b = [[0.0] * len(b) for b in self.biases]
                for x in batch:
                    acts = self._forward(x)
                    # Mean squared error with sigmoid output.
                    delta = [
                        2.0 * (acts[-1][j] - x[j]) * acts[-1][j] * (1.0 - acts[-1][j]) / len(x)
                        for j in range(len(x))
                    ]
                    for layer in range(len(self.weights) - 1, -1, -1):
                        prev = acts[layer]
                        for i in range(len(prev)):
                            for j in range(len(delta)):
                                grad_W[layer][i][j] += prev[i] * delta[j]
                        for j in range(len(delta)):
                            grad_b[layer][j] += delta[j]
                        if layer > 0:
                            W = self.weights[layer]
                            delta = [
                                sum(delta[j] * W[i][j] for j in range(len(delta)))
                                * (1.0 - prev[i] ** 2)
                                for i in range(len(prev))
                            ]
                scale = lr / len(batch)
                for layer in range(len(self.weights)):
                    for i in range(len(self.weights[layer])):
                        for j in range(len(self.weights[layer][i])):
                            self.weights[layer][i][j] -= scale * grad_W[layer][i][j]
                    for j in range(len(self.biases[layer])):
                        self.biases[layer][j] -= scale * grad_b[layer][j]
        return self

    def score(self, x):
        """Reconstruction error."""
        out = self._forward(x)[-1]
        return sum((a - b) ** 2 for a, b in zip(out, x)) / len(x)


def main():
    rows = generate()
    train, test = split(rows)
    X_train = normalise(train, train)
    X_test = normalise(train, test)
    y_train = [r[5] for r in train]
    y_test = [r[5] for r in test]
    normal_train = [x for x, y in zip(X_train, y_train) if y == 0]

    rule_pred = [1 if rule_score(r) >= 5 else 0 for r in test]

    forest = IsolationForest().fit(X_train)
    # Threshold from normal training scores only, so the test labels
    # never influence the operating point.
    forest_threshold = quantile([forest.score(x) for x in normal_train], 0.99)
    forest_pred = [1 if forest.score(x) >= forest_threshold else 0 for x in X_test]

    autoencoder = Autoencoder().train(normal_train)
    ae_threshold = quantile([autoencoder.score(x) for x in normal_train], 0.99)
    ae_pred = [1 if autoencoder.score(x) >= ae_threshold else 0 for x in X_test]

    out = {
        "n": len(rows),
        "anomalies": sum(r[5] for r in rows),
        "train_n": len(train),
        "test_n": len(test),
        "test_anomalies": sum(y_test),
        "threshold_rule": "99th percentile of normal training scores, a 1 percent alert budget on normal traffic",
        "rule_v1": metrics(rule_pred, y_test),
        "isolation_forest": metrics(forest_pred, y_test),
        "autoencoder": metrics(ae_pred, y_test),
        "note": (
            "Synthetic data with a held-out test split. Scores compare the "
            "pipeline on this generator only. They are not real world "
            "detection performance."
        ),
    }
    print(json.dumps(out, indent=2))
    with open("results_v2.json", "w", encoding="utf-8") as handle:
        handle.write(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    main()
