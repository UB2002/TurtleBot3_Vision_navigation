import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2


Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", Device)


class ImageDataset(Dataset):
    def __init__(self):
        df = pd.read_csv("dataset/labels.csv", header=None)
        self.data = df.values
        self.label_map = {"left": 0, "center": 1, "right": 2}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename, label = self.data[idx]
        img = cv2.imread("dataset/images/" + filename)
        img = cv2.resize(img, (84, 84))
        img = img[:, :, ::-1].astype("float32") / 255.0

        img = torch.tensor(img).permute(2, 0, 1)
        y = torch.tensor(self.label_map[label], dtype=torch.long)

        return img, y


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 9 * 9, 256),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def main():
    dataset = ImageDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = CNN().to(Device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 20
    print("\n🔥 Training CNN...")

    for epoch in range(EPOCHS):
        losses = []
        for img, label in loader:
            img, label = img.to(Device), label.to(Device)

            pred = model(img)
            loss = criterion(pred, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        print(f"Epoch {epoch+1}/{EPOCHS}  Loss={sum(losses)/len(losses):.4f}")

    torch.save(model.state_dict(), "turtlebot_cnn.pth")
    print("\n🎉 Training complete! Saved: turtlebot_cnn.pth")


if __name__ == "__main__":
    main()
