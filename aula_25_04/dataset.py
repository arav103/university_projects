import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import torch

class DogsVsCatsDataset(Dataset):
    def __init__(self, data_dir, img_size=50, transform=None):
        self.img_size = img_size
        self.transform = transform
        self.samples = []
        self.labels = {"Cat": 0, "Dog": 1}

        for label_name, label in self.labels.items():
            folder = os.path.join(data_dir, "PetImages", label_name)
            for file in os.listdir(folder):
                path = os.path.join(folder, file)
                try:
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (self.img_size, self.img_size))
                    self.samples.append((img, label))
                except:
                    continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
        return img, torch.tensor(label, dtype=torch.long)
