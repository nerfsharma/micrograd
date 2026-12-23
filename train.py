from nn import MLP

samples = [((0, 0), -1), ((0, 1), 1), ((1, 0), 1), ((1, 1), -1)]


def train():
    model = MLP(2, 4)
    for step in range(501):
        loss = sum((model(x) - y)**2 for x, y in samples) / len(samples)
        if step in (0, 50, 100, 250, 500):
            print(f"Step {step:3d}   MSE {loss.data:.6f}")
        if step == 500:
            break
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad
    return model


if __name__ == "__main__":
    model = train()
    for x, target in samples:
        print(f"{x}  target {target:+d}  prediction {model(x).data:+.4f}")
