import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# SimCLR model as used in the paper with resnet-18 backbone encoder and MLP
# projection layer to 128 dimensions
# ----------------------------
class SimCLRModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = torchvision.models.resnet18(weights=None)
        # Remove final classification layer
        num_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        # MLP projection layer
        self.projection = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, 128)
        )

    def forward(self, x):
        return self.projection(self.encoder(x))


# ----------------------------
# Dataset that produces two different views of each sample using the given
# transform
# ----------------------------
class SimCLRDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, index):
        image, _ = self.dataset[index]
        return self.transform(image), self.transform(image)

    def __len__(self):
        return len(self.dataset)


# ----------------------------
# NT-Xent loss function with temperature 0.1 as used in the paper
# ----------------------------
def nt_xent_loss(z_i, z_j, temperature=0.1):
    # Normalize (so that dot product = cosine similarity)
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)

    # Concatenate along batch dimension
    z = torch.cat([z_i, z_j], dim=0)

    # Cosine similarity matrix scaled by temperature
    sim = torch.matmul(z, z.T) / temperature

    # Mask to remove self-similarity
    N = z_i.size(0)
    mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    # Positive pairs:
    # For i in [0, N-1], positive is i+N
    # For i in [N, 2N-1], positive is i-N
    positives = torch.cat([
        torch.arange(N, 2 * N, device=z.device),
        torch.arange(0, N, device=z.device)
    ])

    # Cross entropy loss
    loss = F.cross_entropy(sim, positives)
    return loss


# ----------------------------
# Train a SimCLRModel on the given dataset using the given transform
# The paper used batch size 512 and trained for 500 epochs
# Returns the trained model
# ----------------------------
def train_simclr(dataset, transform, batch_size=512, epochs=500, num_workers=4):
    train_dataset = SimCLRDataset(dataset, transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    model = SimCLRModel().to(device)

    # SGD optimizer and cosine scheduler as used in the paper
    optimizer = torch.optim.SGD(model.parameters(), lr=0.4, momentum=0.9, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    model.train()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_i, x_j in tqdm(train_loader):
            x_i, x_j = x_i.to(device), x_j.to(device)
            z_i = model(x_i)
            z_j = model(x_j)
            loss = nt_xent_loss(z_i, z_j)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss / len(train_loader):.4f}")
    return model

# ----------------------------
# Transforms
# ----------------------------

# Standard CIFAR10 normalization
cifar10_transform = T.Compose([
    T.ToTensor(),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
])

# Random image transforms as used in the paper + normalization
simclr_transform = T.Compose([
    T.RandomResizedCrop(32, scale=(0.2, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    T.RandomGrayscale(p=0.2),
    cifar10_transform
])


# ----------------------------
# Extract embeddings from a trained SimCLR model
# ----------------------------
def get_embeddings(dataset, dataset_name, epochs, seed, batch_size=512):
    # Load existing trained model if it exists
    filename = f"simclr-{dataset_name}-{epochs}-{seed}-{batch_size}.pt"
    if os.path.exists(filename):
        print(f"Loading {filename}...")
        model = torch.load(filename, weights_only=False, map_location=device)
    else:
        print(f"Training SimCLR for {epochs} epochs...")
        model = train_simclr(dataset, simclr_transform, batch_size=batch_size, epochs=epochs, num_workers=4)
        print(f"Saving {filename}...")
        torch.save(model, filename)

    # Extract embeddings
    model.eval()
    embeddings = []
    with torch.no_grad():
        for x, _ in dataset:
            x = cifar10_transform(x)
            # Batch size is 1 since not using a DataLoader
            x = x.unsqueeze(0).to(device)
            # Use encoder output not projection!
            h = model.encoder(x)
            h = F.normalize(h, dim=1)
            embeddings.append(h.cpu())
    return torch.cat(embeddings, dim=0)


# ----------------------------
# Test
# ----------------------------
if __name__ == "__main__":
    torch.manual_seed(42)
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    embeddings = get_embeddings(dataset, 'cifar10', 10, 42)
    print(embeddings)
    print(embeddings.shape) # [50000, 512]
