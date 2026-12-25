import torch


def evaluate(model, criterion, dataloader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * X_batch.shape[0]

    mean_loss = total_loss / len(dataloader.dataset)

    return mean_loss
