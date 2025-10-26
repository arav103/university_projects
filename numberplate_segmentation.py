import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms


# -------------------------------------------------------
# Dataset Definition
# -------------------------------------------------------
class CarSegDataset(torch.utils.data.Dataset):
    """Custom dataset for car segmentation."""

    def __init__(self, folder_path: str, transform=None):
        self.dataset_bbox = {
            "01.bmp": [50, 167, 49, 25],
            "02.bmp": [97, 171, 60, 22],
            "03.bmp": [52, 161, 43, 22],
            "04.bmp": [145, 98, 49, 29],
            "05.bmp": [91, 150, 69, 30],
            "06.bmp": [153, 187, 78, 45],
            "07.bmp": [98, 131, 58, 23],
            "08.bmp": [100, 121, 65, 27],
            "09.bmp": [116, 120, 57, 24],
        }

        self.dataset_poly = {
            "01.bmp": [[50, 167], [102, 169], [100, 192], [49, 190]],
            "02.bmp": [[97, 173], [159, 172], [159, 195], [97, 195]],
            "03.bmp": [[52, 166], [95, 161], [95, 182], [50, 186]],
            "04.bmp": [[146, 100], [192, 102], [194, 128], [147, 128]],
            "05.bmp": [[95, 158], [155, 152], [160, 174], [96, 181]],
            "06.bmp": [[155, 189], [230, 192], [230, 232], [154, 228]],
            "07.bmp": [[101, 133], [157, 133], [157, 156], [100, 155]],
            "08.bmp": [[101, 123], [163, 121], [164, 146], [101, 149]],
            "09.bmp": [[116, 120], [171, 121], [174, 143], [117, 144]],
        }

        self.folder_path = folder_path
        self.transform = transform

        self.images = {
            f: cv2.imread(os.path.join(folder_path, "cars", f))
            for f in self.dataset_poly
        }
        self.masks = {
            f: cv2.imread(os.path.join(folder_path, "masks", f), cv2.IMREAD_GRAYSCALE)
            for f in self.dataset_poly
        }

    def __len__(self):
        return len(self.dataset_poly)

    def __getitem__(self, idx):
        file_name = f"{idx + 1:02d}.bmp"
        rect_x, rect_y, rect_w, rect_h = self.dataset_bbox[file_name]

        image = self.images[file_name]
        mask = self.masks[file_name]

        if self.transform:
            image = self.transform(image)
            mask = torch.from_numpy(mask)

        label_bbox = torch.tensor([rect_x, rect_y, rect_w, rect_h], dtype=torch.float32)
        return image, mask


# -------------------------------------------------------
# Model Definition
# -------------------------------------------------------
class SegNetwork(nn.Module):
    """Simple encoder-decoder network for segmentation."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        nx = 50
        self.conv1 = nn.Conv2d(3, nx, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(nx, nx, 3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(nx, nx, 3, padding=1, bias=False)
        self.conv4 = nn.Conv2d(nx, nx, 3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(nx, nx, 3, padding=1, bias=False)
        self.conv6 = nn.Conv2d(nx, num_classes, 3, padding=1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2, id_x2 = F.max_pool2d(x1, 2, stride=2, return_indices=True)

        x3 = self.relu(self.conv2(x2))
        x4, id_x4 = F.max_pool2d(x3, 2, stride=2, return_indices=True)

        x5 = self.relu(self.conv3(x4))
        x6, id_x6 = F.max_pool2d(x5, 2, stride=2, return_indices=True)

        x7 = F.max_unpool2d(x6, id_x6, kernel_size=2, stride=2)
        x7 = self.relu(self.conv4(x7)) + x4

        x8 = F.max_unpool2d(x7, id_x4, kernel_size=2, stride=2)
        x8 = self.relu(self.conv5(x8)) + x3

        x9 = F.max_unpool2d(x8, id_x2, kernel_size=2, stride=2)
        x9 = self.conv6(x9)

        return x9


# -------------------------------------------------------
# Training Routine
# -------------------------------------------------------
def train_model(model, dataloader, device, epochs=100, lr=0.01):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    loss_history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for img, mask in dataloader:
            img, mask = img.to(device, dtype=torch.float32), mask.to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(img)
            loss = criterion(outputs, mask)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    plt.figure()
    plt.plot(loss_history, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.show()


# -------------------------------------------------------
# Evaluation
# -------------------------------------------------------
def evaluate_model(model, dataloader, device):
    model.eval()
    with torch.no_grad():
        for img, mask in dataloader:
            img = img.to(device, dtype=torch.float32)
            output = model(img)
            preds = torch.argmax(output, dim=1).cpu().numpy()[0]

            img_np = img.cpu().numpy()[0].transpose(1, 2, 0)
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.title("Input Image")
            plt.imshow(img_np)
            plt.subplot(1, 2, 2)
            plt.title("Predicted Mask")
            plt.imshow(preds, cmap="gray")
            plt.show()
            break


# -------------------------------------------------------
# Main
# -------------------------------------------------------
if __name__ == "__main__":
    # Modify to your dataset directory
    dataset_path = r"D:\Projects\CarSegDataset"

    transform_pipeline = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((256, 256)),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])

    dataset = CarSegDataset(folder_path=dataset_path, transform=transform_pipeline)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SegNetwork(num_classes=2).to(device)

    train_model(model, dataloader, device, epochs=50, lr=0.001)
    evaluate_model(model, dataloader, device)
