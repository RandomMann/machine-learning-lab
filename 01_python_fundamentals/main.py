from metrics import calculate_mse, analyze_losses, filter_losses

predictions = [1.2, 2.8, 4.1]
targets = [1.0, 3.0, 4.0]
losses = [0.95, 0.82, 0.63, 0.41, 0.28, 0.19]

min_loss, max_loss, avg_loss, improvement = analyze_losses(losses)

print(min_loss)
print(max_loss)
print(avg_loss)
print(improvement)