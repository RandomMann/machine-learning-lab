def train(model, optimizer, criterion, dataloader, epochs):
    model.train()
    loss_history = []

    for epoch in range(epochs):
        total_loss = 0.0

        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()

            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.shape[0]

        mean_loss = total_loss / len(dataloader.dataset)
        loss_history.append(mean_loss)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {mean_loss:.4f}")

    return loss_history
