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
