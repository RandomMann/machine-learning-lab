def calculate_squared_error(y_prediction, y_target):
	squared_error = (y_prediction - y_target) ** 2
	return squared_error

def calculate_mean(values):
	mean = sum(values) / len(values)
	return mean

def calculate_mse(predictions, targets):
	squared_errors = []
	for i in range(len(predictions)):
		squared_error = calculate_squared_error(predictions[i], targets[i])
		squared_errors.append(squared_error)
	mse = calculate_mean(squared_errors)
	return mse

def filter_losses(losses, threshold=0.5):
	filtered_losses = [value for value in losses if value < threshold]
	return filtered_losses

def analyze_losses(losses):
	min_loss = min(losses)
	max_loss = max(losses)
	average_loss = calculate_mean(losses)
	loss_improvement = losses[0] - losses[-1]
	return(min_loss, max_loss, average_loss, loss_improvement)


predictions = [1.2, 2.8, 4.1]
targets = [1.0, 3.0, 4.0]
losses = [0.95, 0.82, 0.63, 0.41, 0.28, 0.19]

mse_for_now = calculate_mse(predictions, targets)

minimum_loss, maximum_loss, average_loss, loss_improvement = analyze_losses(losses)

result_1 = filter_losses(losses)
result_2 = filter_losses(losses, 0.3)
result_3 = filter_losses(losses, threshold=0.7)

print(f"Minimum loss: {minimum_loss}")
print(f"Maximum loss: {maximum_loss}")
print(f"Average loss: {average_loss:.4f}")
print(f"Loss improvement: {loss_improvement:.2f}")

print(result_1)
print(result_2)
print(result_3)