def calculate_squared_error(list(y_prediction), list(y_target)):
	squared_error = (y_prediction - y_target) ** 2
	return squared_error

def calculate_mean(x_index):
	mean = sum(x_index) / len(x_index)
	return mean

predictions = [1.2, 2.8, 4.1]
targets = [1.0, 3.0, 4.0]

set_squared_error = calculate_squared_error(predictions, targets)
predictions_mean = calculate_mean(predictions)
targets_mean = calculate_mean(targets)

print(set_squared_error)
print(predictions_mean)
print(targets_mean)