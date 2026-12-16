import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# ---------------- Device ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Hyperparameters ----------------
input_size = 28          # each image row is one time step with 28 features
sequence_length = 28     # 28 rows per image
num_layers = 2
hidden_size = 256        # 256 * 28 = 7168
num_classes = 10
learning_rate = 0.001
batch_size = 64
num_epochs = 3


# ---------------- Model ----------------
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size * sequence_length, num_classes)

    def forward(self, x):
        # Initial hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        # out: (batch, seq_len, hidden_size)
        out, _ = self.rnn(x, h0)

        # Flatten all time steps: (batch, seq_len * hidden_size)
        out = out.reshape(out.shape[0], -1)

        # Classify: (batch, num_classes)  <- call fc only ONCE
        out = self.fc(out)
        return out


# ---------------- Accuracy check ----------------
def check_accuracy(loader, model):
    split = "training" if loader.dataset.train else "test"
    print(f"Checking accuracy on {split} data")
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device).squeeze(1)   # (batch, 1, 28, 28) -> (batch, 28, 28)
            y = y.to(device)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum().item()
            num_samples += predictions.size(0)

    acc = float(num_correct) / float(num_samples) * 100
    print(f"Got {num_correct} / {num_samples} with accuracy {acc:.2f}%")
    model.train()
    return acc


def main():
    # ---------------- Data ----------------
    train_dataset = datasets.MNIST(
        root="dataset/", train=True, transform=transforms.ToTensor(), download=True
    )
    test_dataset = datasets.MNIST(
        root="dataset/", train=False, transform=transforms.ToTensor(), download=True
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ---------------- Model, loss, optimizer ----------------
    model = RNN(input_size, hidden_size, num_layers, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # ---------------- Training ----------------
    for epoch in range(num_epochs):
        for batch_idx, (data, targets) in enumerate(train_loader):
            data = data.to(device).squeeze(1)   # (batch, 28, 28)
            targets = targets.to(device)

            # Forward
            scores = model(data)
            loss = criterion(scores, targets)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx % 200 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}] "
                      f"Step [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}")

    # ---------------- Evaluation ----------------
    check_accuracy(train_loader, model)
    check_accuracy(test_loader, model)


if __name__ == "__main__":
    main()