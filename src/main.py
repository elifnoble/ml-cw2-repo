import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.models import resnet18
import matplotlib.pyplot as plt
import pandas as pd
import time

from simclr import get_embeddings, SimCLRModel, cifar10_transform
from sampling import sample_typiclust, sample_random, sample_uncertainty, sample_typiclust_balanced

# ----------------------------
# Config
# ----------------------------
RANDOM_SEED = 123
BATCH_SIZE = 512
AL_ROUNDS = 6
EVAL_ROUNDS = 10
EVAL_EPOCHS = 200
SIMCLR_EPOCHS = 500

device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# Model
# ----------------------------
def get_model(num_classes=10):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)

# ----------------------------
# Transforms
# ----------------------------
train_transform = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    cifar10_transform   # normalization
])

# Just normalization for the test set
test_transform = cifar10_transform

# ----------------------------
# Train
#
# As per the paper, for evaluation training "we trained a ResNet18 on the
# labeled set, optimizing using SGD with 0.9 momentum and Nesterov momentum.
# The initial learning rate is 0.025 and was modified using a cosine scheduler.
# The augmentations used are random crops and horizontal flips."
# ----------------------------
def train(model, loader, epochs=EVAL_EPOCHS):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.025, momentum=0.9, weight_decay=0.0003, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        #print(f"Epoch {epoch+1}, Loss {total:.3f}")

# ----------------------------
# Evaluate
# ----------------------------
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

# ----------------------------
# Active Learning Loop
# ----------------------------
def run_experiment(embeddings, sample_fn, name, budget):
    print(f"Testing {name} sampling with budget {budget}...")

    train_set = datasets.CIFAR10('./data', train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10('./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    # Need a train dataset with the test_transform for uncertainty sampling
    eval_set = datasets.CIFAR10('./data', train=True, download=True, transform=test_transform)

    all_idx = np.arange(len(train_set))
    labeled_idx = np.empty(0, dtype=np.int64)

    acc_list = []
    model = None
    for r in range(AL_ROUNDS):
        # Sampling
        new_idx = sample_fn(embeddings, labeled_idx, budget, model, eval_set)
        labeled_idx = np.concatenate([labeled_idx, new_idx])

        train_loader = DataLoader(
            Subset(train_set, labeled_idx),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        # Training and evaluation
        acc = 0
        for _ in range(EVAL_ROUNDS):
            model = get_model()
            train(model, train_loader)
            acc += evaluate(model, test_loader)
        acc = acc / EVAL_ROUNDS
        acc_list.append(acc)
        print(f"Round {r+1}, {name} Accuracy: {acc:.4f}")

    return acc_list

# ----------------------------
# Save and plot results
# ----------------------------
def save_and_plot_results(results, budget):
    # Save results to csv
    filename = f'output-{budget}-{RANDOM_SEED}-{int(time.time())}'
    df = pd.DataFrame(results)
    df.to_csv(f'{filename}.csv', index=False)

    # Generate x-axis: budget + (budget * index)
    num_points = len(next(iter(results.values())))
    x = [budget + (budget * i) for i in range(num_points)]

    # Plot each series
    plt.figure()
    for label, y_values in results.items():
        plt.plot(x, y_values, marker='o', label=label)

    # Labels and styling
    plt.title('Low Budget Sampling Comparison')
    plt.xlabel('Cumulative Budget')
    plt.ylabel('Accuracy %')
    plt.legend()
    plt.grid(True)

    # Save graph
    plt.savefig(f'{filename}.png')

# ----------------------------
# Run experiments
# ----------------------------
if __name__ == "__main__":
    sampling_methods = {
        'Random': sample_random,
        'Uncertainty': sample_uncertainty,
        'TypiClust': sample_typiclust,
        'TypiClust-Balanced': sample_typiclust_balanced,
    }

    # Precompute embeddings for TypiClust
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    dataset = datasets.CIFAR10(root='./data', train=True, download=True)
    embeddings = get_embeddings(dataset, 'cifar10', SIMCLR_EPOCHS, RANDOM_SEED, batch_size=512)

    for budget in [10, 50]:
    #for budget in [10]:
        results = {}
        for method_name in sampling_methods.keys():
            method_fn = sampling_methods[method_name]
            np.random.seed(RANDOM_SEED)
            torch.manual_seed(RANDOM_SEED)
            r1 = run_experiment(embeddings, method_fn, method_name, budget)
            r2 = run_experiment(embeddings, method_fn, method_name, budget)
            r3 = run_experiment(embeddings, method_fn, method_name, budget)
            results[method_name] = [(x + y + z) / 3 for x,y,z in zip(r1, r2, r3)]
        save_and_plot_results(results, budget)
