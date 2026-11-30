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



predictions = [1.2, 2.8, 4.1]
targets = [1.0, 3.0, 4.0]


mse_for_now = calculate_mse(predictions, targets)
print(mse_for_now)