from pathlib import Path
import random
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt


# ============================================================
# Beállítások
# ============================================================

DATASET_DIR = Path("dataset")

MODEL_FILE = "color_classifier.pth"

BATCH_SIZE = 32
MAX_EPOCHS = 100
LEARNING_RATE = 0.001

# Ha ennyi epochon keresztül nem javul a validation loss,
# leállítjuk a tanítást.
EARLY_STOPPING_PATIENCE = 12

SEED = 42

IMAGE_SIZE = 128


# ============================================================
# Reprodukálhatóság
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# CPU / GPU kiválasztása
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Használt eszköz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Képtranszformáció
# ============================================================

# Szándékosan nincs ColorJitter vagy egyéb színaugmentáció.
#
# A dataset maga tartalmazza a különböző valós árnyalatokat,
# ezért nem akarjuk mesterségesen megváltoztatni a színeket.

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


# ============================================================
# Datasetek betöltése
# ============================================================

train_dataset = datasets.ImageFolder(
    root=DATASET_DIR / "train",
    transform=transform
)

val_dataset = datasets.ImageFolder(
    root=DATASET_DIR / "val",
    transform=transform
)

test_dataset = datasets.ImageFolder(
    root=DATASET_DIR / "test",
    transform=transform
)


# Ellenőrizzük, hogy mindhárom datasetben ugyanazok az osztályok vannak

if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError(
        "A train és validation osztályok nem egyeznek!"
    )

if train_dataset.class_to_idx != test_dataset.class_to_idx:
    raise ValueError(
        "A train és test osztályok nem egyeznek!"
    )


class_names = train_dataset.classes
num_classes = len(class_names)


print("\nOsztályok:")
print(train_dataset.class_to_idx)

print("\nDataset méretek:")
print(f"Train:      {len(train_dataset)}")
print(f"Validation: {len(val_dataset)}")
print(f"Test:       {len(test_dataset)}")


# ============================================================
# DataLoaderek
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# CNN modell
# ============================================================

class ColorClassifier(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            # 128x128
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64x64
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32x32
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Mérettől függetlenül 1x1-re átlagol
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Dropout(0.2),

            nn.Linear(
                64,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


model = ColorClassifier(
    num_classes=num_classes
)

model = model.to(device)


print("\nModell:")
print(model)


# ============================================================
# Tanítás beállításai
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Ha a validation loss már nehezen javul,
# csökkentjük a learning rate-et.

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=4
)


# ============================================================
# Egy epoch futtatása
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0

    correct = 0
    total = 0


    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)


        if training:
            optimizer.zero_grad()


        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )


            if training:
                loss.backward()
                optimizer.step()


        running_loss += (
            loss.item()
            * images.size(0)
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


    average_loss = (
        running_loss / total
    )

    accuracy = (
        correct / total
    )


    return average_loss, accuracy


# ============================================================
# Training
# ============================================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []


best_val_loss = float("inf")

best_model_state = None
best_epoch = 0

epochs_without_improvement = 0


print("\n======================================")
print("Tanítás indítása")
print("======================================\n")


for epoch in range(1, MAX_EPOCHS + 1):


    train_loss, train_accuracy = run_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )


    val_loss, val_accuracy = run_epoch(
        model,
        val_loader,
        criterion
    )


    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)


    scheduler.step(val_loss)


    current_lr = optimizer.param_groups[0]["lr"]


    print(
        f"Epoch {epoch:3d}/{MAX_EPOCHS} | "
        f"Train loss: {train_loss:.6f} | "
        f"Train acc: {train_accuracy * 100:6.2f}% | "
        f"Val loss: {val_loss:.6f} | "
        f"Val acc: {val_accuracy * 100:6.2f}% | "
        f"LR: {current_lr:.6f}"
    )


    # ========================================================
    # Legjobb modell mentése RAM-ba
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0


    else:

        epochs_without_improvement += 1


    # ========================================================
    # Early stopping
    # ========================================================

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            "\nEarly stopping: "
            f"{EARLY_STOPPING_PATIENCE} epoch óta "
            "nem javult a validation loss."
        )

        break


# ============================================================
# Legjobb modell visszatöltése
# ============================================================

model.load_state_dict(
    best_model_state
)


print("\n======================================")
print(
    f"Legjobb modell: epoch {best_epoch}"
)
print(
    f"Legjobb validation loss: "
    f"{best_val_loss:.6f}"
)
print("======================================\n")


# ============================================================
# Modell mentése
# ============================================================

torch.save(
    {
        "model_state_dict":
            model.state_dict(),

        "class_to_idx":
            train_dataset.class_to_idx,

        "classes":
            train_dataset.classes,

        "image_size":
            IMAGE_SIZE,

        "architecture":
            "ColorClassifier"
    },

    MODEL_FILE
)


print(
    f"Modell elmentve: {MODEL_FILE}"
)


# ============================================================
# Test dataset kiértékelése
# ============================================================

model.eval()


test_loss = 0.0

correct = 0
total = 0


confusion_matrix = torch.zeros(
    num_classes,
    num_classes,
    dtype=torch.int64
)


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)


        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )


        test_loss += (
            loss.item()
            * images.size(0)
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


        # Confusion matrix
        for true_label, predicted_label in zip(
            labels.cpu(),
            predicted.cpu()
        ):

            confusion_matrix[
                true_label,
                predicted_label
            ] += 1


test_loss /= total

test_accuracy = correct / total


print("\n======================================")
print("TEST EREDMÉNY")
print("======================================")

print(
    f"Test loss:     {test_loss:.6f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# Színenkénti pontosság
# ============================================================

print("\nPontosság színenként:\n")


for i, class_name in enumerate(class_names):

    class_total = (
        confusion_matrix[i]
        .sum()
        .item()
    )

    class_correct = (
        confusion_matrix[i, i]
        .item()
    )


    class_accuracy = (
        class_correct / class_total
    )


    print(
        f"{class_name:10s}: "
        f"{class_correct:2d}/{class_total:2d} "
        f"= {class_accuracy * 100:6.2f}%"
    )


print("\nConfusion matrix:")
print(confusion_matrix.numpy())


# ============================================================
# Loss görbe
# ============================================================

epochs = range(
    1,
    len(train_losses) + 1
)


plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    train_losses,
    label="Train loss"
)

plt.plot(
    epochs,
    val_losses,
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Training és validation loss"
)

plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    "training_loss.png",
    dpi=150
)

plt.show()


# ============================================================
# Accuracy görbe
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    np.array(train_accuracies) * 100,
    label="Train accuracy"
)

plt.plot(
    epochs,
    np.array(val_accuracies) * 100,
    label="Validation accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy [%]")

plt.title(
    "Training és validation accuracy"
)

plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    "training_accuracy.png",
    dpi=150
)

plt.show()


# ============================================================
# Confusion matrix ábra
# ============================================================

cm = confusion_matrix.numpy()


plt.figure(figsize=(8, 7))

plt.imshow(cm)

plt.title("Test confusion matrix")

plt.xlabel("Predicted")
plt.ylabel("True")

plt.xticks(
    range(num_classes),
    class_names,
    rotation=45
)

plt.yticks(
    range(num_classes),
    class_names
)


# Számok kiírása a cellákba

for i in range(num_classes):

    for j in range(num_classes):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.colorbar()

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=150
)

plt.show()


print("\nKész.")