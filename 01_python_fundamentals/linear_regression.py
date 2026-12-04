class LinearRegression:
    def __init__(self, weight, bias, learning_rate):
        self.weight = weight
        self.bias = bias
        self.learning_rate = learning_rate
        self.loss_history = []

    def predict(self, x):
        prediction = self.weight * x + self.bias
        return prediction

    def calculate_loss(self, predictions, targets):

        sum_error = 0

        for i in range(len(predictions)):
            sum_error = sum_error + ((predictions[i] - targets[i]) ** 2) 

        mse = sum_error / len(predictions)
        self.loss_history.append(mse)

        return mse
        


model = LinearRegression(2.0, 1.0, 0.1)
print(model.predict(3.0))
print(model.learning_rate)
print(model.loss_history)

predictions = [3.0, 5.0, 7.0]
targets = [2.0, 4.0, 8.0]

print(model.calculate_loss(predictions, targets))
print(model.loss_history)