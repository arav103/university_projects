import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

def evaluate(model, dataset, device):
    loader = DataLoader(dataset, batch_size=64)
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds.extend(outputs.argmax(1).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    acc = accuracy_score(targets, preds)
    print(f"Validation Accuracy: {acc:.3f}")
