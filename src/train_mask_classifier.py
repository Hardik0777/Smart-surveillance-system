import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time
import os

def main():
    # ====================================
    #           CONFIG
    # ====================================
    TRAIN_DIR = "Face Mask Dataset/Train"
    VAL_DIR = "Face Mask Dataset/Validation"
    BATCH_SIZE = 32
    EPOCHS = 5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {DEVICE}")

    # ====================================
    #         LOAD DATA
    # ====================================
    transform_train = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    transform_val = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    print("Loading dataset...")
    train_data = datasets.ImageFolder(TRAIN_DIR, transform_train)
    val_data = datasets.ImageFolder(VAL_DIR, transform_val)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0)

    print(f"Classes: {train_data.classes}")
    print(f"Train images: {len(train_data)}")
    print(f"Val images: {len(val_data)}")

    # ====================================
    #          MODEL
    # ====================================
    print("\nLoading MobileNetV2...")
    model = models.mobilenet_v2(pretrained=True)

    for param in model.features[:14].parameters():
        param.requires_grad = False

    model.classifier[1] = nn.Linear(1280, 2)
    model = model.to(DEVICE)
    print("Model ready!")

    # ====================================
    #         TRAINING
    # ====================================
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_acc = 0

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        start_time = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)}", end="\r")

        train_acc = 100 * correct / total
        train_loss = running_loss / len(train_loader)

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100 * val_correct / val_total
        epoch_time = time.time() - start_time

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Loss: {train_loss:.4f} | "
              f"Train: {train_acc:.1f}% | "
              f"Val: {val_acc:.1f}% | "
              f"Time: {epoch_time:.0f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'mask_classifier.pth')
            print(f"  >>> Saved best model! (Val Acc: {val_acc:.1f}%)")

    print("\n" + "=" * 60)
    print(f"TRAINING COMPLETE!")
    print(f"Best Validation Accuracy: {best_acc:.1f}%")
    print(f"Model saved as: mask_classifier.pth")
    print("=" * 60)

    # Export to ONNX
    print("\nExporting to ONNX...")
    model.eval()
    model = model.to("cpu")
    dummy = torch.randn(1, 3, 128, 128)
    torch.onnx.export(model, dummy, "mask_classifier.onnx",
                      input_names=['input'],
                      output_names=['output'])
    print("Exported: mask_classifier.onnx")
    print("DONE!")


if __name__ == '__main__':
    main()