import mne
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import os

mne.set_log_level('WARNING')

# ---- paths ----
EPOCHS_PATH = '/rds/general/user/ys5320/home/eeg_project/data/subject_A01_epochs-epo.fif'
FIG_DIR     = '/rds/general/user/ys5320/home/eeg_project/figures'
os.makedirs(FIG_DIR, exist_ok=True)

# ---- device ----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ---- load data ----
epochs = mne.read_epochs(EPOCHS_PATH)
X = epochs.copy().pick('eeg').get_data().astype(np.float32)  # (288, 22, 1126)
y = (epochs.events[:, 2] - 1).astype(np.int64)               # 0-3
print(f'X: {X.shape}, y: {y.shape}')

# ---- model ----
class EEGNet(nn.Module):
    def __init__(self, n_classes=4, n_channels=22, n_timepoints=1126,
                 F1=8, D=2, F2=16, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 125), padding=(0, 62), bias=False),
            nn.BatchNorm2d(F1)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1, F1*D, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1*D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(F1*D, F1*D, kernel_size=(1, 16), padding=(0, 8), bias=False),
            nn.Conv2d(F1*D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout)
        )
        self._to_linear = self._get_flat_size(n_channels, n_timepoints)
        self.classifier = nn.Linear(self._to_linear, n_classes)

    def _get_flat_size(self, n_channels, n_timepoints):
        x = torch.zeros(1, 1, n_channels, n_timepoints)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x.view(1, -1).shape[1]

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ---- training function ----
def train_model(model, X_train, y_train, n_epochs=300, batch_size=32, lr=1e-3):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train).unsqueeze(1).to(device)
    y_t = torch.tensor(y_train).to(device)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

    losses = []
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        losses.append(epoch_loss / len(loader))
        if (epoch+1) % 50 == 0:
            print(f'  Epoch {epoch+1}/{n_epochs}, loss: {losses[-1]:.4f}')
    return losses

# ---- cross validation ----
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []
all_preds = np.zeros_like(y)
all_losses = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
    print(f'\nFold {fold+1}/5')
    model = EEGNet(n_classes=4, n_channels=22, n_timepoints=1126)
    losses = train_model(model, X[train_idx], y[train_idx], n_epochs=300)
    all_losses.append(losses)

    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X[test_idx]).unsqueeze(1).to(device)
        preds = model(X_test_t).argmax(dim=1).cpu().numpy()
    all_preds[test_idx] = preds

    acc = accuracy_score(y[test_idx], preds)
    cv_scores.append(acc)
    print(f'  Fold {fold+1} accuracy: {acc:.3f}')

print(f'\nEEGNet accuracy: {np.mean(cv_scores):.3f} +/- {np.std(cv_scores):.3f}')
print(f'Chance level:    0.250')

# ---- plot loss curves ----
fig, ax = plt.subplots(figsize=(10, 4))
for i, losses in enumerate(all_losses):
    ax.plot(losses, alpha=0.7, label=f'Fold {i+1}')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('EEGNet training loss per fold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/eegnet_loss.png', dpi=150)

# ---- confusion matrix ----
class_names = ['left_hand', 'right_hand', 'feet', 'tongue']
cm = confusion_matrix(y, all_preds)
fig, ax = plt.subplots(figsize=(7, 7))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(class_names, rotation=45, ha='right')
ax.set_yticklabels(class_names)
for i in range(4):
    for j in range(4):
        ax.text(j, i, cm[i,j], ha='center', va='center',
                color='white' if cm[i,j] > cm.max()/2 else 'black')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title(f'EEGNet Confusion Matrix (acc={np.mean(cv_scores):.3f})')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/eegnet_confusion.png', dpi=150)
print('Figures saved.')