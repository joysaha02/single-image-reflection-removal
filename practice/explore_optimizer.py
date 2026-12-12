import math
import torch


def run(name, lr, steps=100):
    p = torch.tensor([5.0, 1.0], requires_grad=True)          # (a, b)
    if name == "SGD":
        opt = torch.optim.SGD([p], lr=lr)                       # plain gradient descent
    else:
        opt = torch.optim.AdamW([p], lr=lr, weight_decay=0)
    print(f"\n{name}, lr = {lr}")
    for step in range(steps + 1):
        loss = p[0] ** 2 + 100 * p[1] ** 2
        if step in (0, 10, 25, 50, 100):
            print(f"  step {step:3d}: loss = {loss.item():.4g}")
        opt.zero_grad()
        loss.backward()
        opt.step()


def schedule_demo():
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    total = 30000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    print("\ncosine learning-rate schedule:")
    for i in range(total + 1):
        if i in (0, 7500, 15000, 22500, 30000):
            print(f"  step {i:5d}: lr = {sched.get_last_lr()[0]:.2e}")
        opt.step()
        sched.step()


def main():
    run("SGD", 0.009)       # just below the stability limit
    run("SGD", 0.011)       # just above it
    run("Adam", 0.1)
    schedule_demo()


if __name__ == "__main__":
    main()
