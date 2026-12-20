"""Training loop with TensorBoard logging and early stopping on validation loss."""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.tensorboard import SummaryWriter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_input(batch):
    """uint8 NHWC array -> float NCHW tensor scaled to [-1, 1]."""
    x = torch.from_numpy(batch).to(DEVICE).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1


def class_weights(y, n_classes=4):
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def predict(model, x, batch_size=128):
    model.eval()
    out = [model(to_input(np.array(x[i:i + batch_size]))).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def fit(model, x_train, y_train, x_val, y_val, log_dir, epochs=15, lr=1e-3,
        batch_size=64, patience=3, seed=42, augment=None,
        optimizer="Adam", weight_decay=0.0, cosine=False, amp=False):
    """Train, keep the epoch with the lowest validation loss, return (model, history, seconds).

    The defaults are the Week 2 baseline settings. Week 3 also uses AdamW, a
    cosine learning-rate schedule, augmentation and mixed precision.
    """
    model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    optimizer = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[optimizer](
        model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr / 100) if cosine else None
    amp = amp and DEVICE == "cuda"
    scaler = torch.amp.GradScaler(DEVICE, enabled=amp)
    rng = np.random.default_rng(seed)
    y_val_t = torch.from_numpy(y_val)
    val_loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train).cpu())
    best, best_state, bad_epochs, history = float("inf"), None, 0, []
    start = time.time()
    with SummaryWriter(str(log_dir)) as writer:
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(x_train))
            total, correct = 0.0, 0
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                x = to_input(x_train[idx])
                if augment is not None:
                    x = augment(x)
                y = torch.from_numpy(y_train[idx]).to(DEVICE)
                with torch.autocast(DEVICE, enabled=amp):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item() * len(idx)
                correct += (logits.argmax(1) == y).sum().item()
            if scheduler:
                scheduler.step()
            logits = predict(model, x_val)
            pred = logits.argmax(1).numpy()
            row = {"epoch": epoch, "train_loss": total / len(order), "train_acc": correct / len(order),
                   "val_loss": val_loss_fn(logits, y_val_t).item(), "val_acc": float((pred == y_val).mean()),
                   "val_f1": f1_score(y_val, pred, average="macro")}
            history.append(row)
            writer.add_scalar("loss/train", row["train_loss"], epoch)
            writer.add_scalar("loss/val", row["val_loss"], epoch)
            writer.add_scalar("accuracy/train", row["train_acc"], epoch)
            writer.add_scalar("accuracy/val", row["val_acc"], epoch)
            writer.add_scalar("f1/val", row["val_f1"], epoch)
            print("  ".join(f"{k} {v:.4f}" if k != "epoch" else f"epoch {v:2d}" for k, v in row.items()), flush=True)
            if row["val_loss"] < best:
                best, best_state, bad_epochs = row["val_loss"], copy.deepcopy(model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"early stopping: no better validation loss for {patience} epochs")
                    break
    model.load_state_dict(best_state)
    return model, history, time.time() - start
