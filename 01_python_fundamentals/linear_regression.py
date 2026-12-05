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

    def calculate_gradients(self, inputs, targets):

        grad_w_sum = 0
        grad_b_sum = 0

        for i in range(len(targets)):
            grad_w_sum = grad_w_sum + (self.predict(inputs[i]) - targets[i]) * inputs[i]
            grad_b_sum = grad_b_sum + (self.predict(inputs[i]) - targets[i])

        grad_w = (2 * grad_w_sum) / len(inputs)
        grad_b = (2 * grad_b_sum) / len(inputs)

        return grad_w, grad_b

    def update_parameters(self, grad_w, grad_b):

        self.weight = self.weight - (self.learning_rate * grad_w)
        self.bias = self.bias - (self.learning_rate * grad_b)

    def fit(self, inputs, targets, epochs):
        
        for i in range(epochs):

            predictions = []

            for value in inputs:
                prediction = self.predict(value)
                predictions.append(prediction)
            loss = self.calculate_loss(predictions, targets)
            gd = self.calculate_gradients(inputs, targets)
            self.update_parameters(gd[0], gd[1])


model = LinearRegression(0.0, 0.0, 0.05)

inputs = [1.0, 2.0, 3.0]
targets = [3.0, 5.0, 7.0]

model.fit(inputs, targets, epochs=1000)

print(model.weight)
print(model.bias)
print(model.loss_history[0])
print(model.loss_history[-1])
print(len(model.loss_history))