import numpy as np


x = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([[0], [1], [1], [0]])  # Expected XOR outputs (column vector)


np.random.seed(42)  # Fix random numbers for same result every time

input_neurons = 2   # Two inputs
hidden_neurons = 2  # Two neurons in hidden layer (enough to learn XOR)
output_neurons = 1  # One output neuron (0 or 1)

# Random initialization of weights and biases
w1 = np.random.rand(input_neurons, hidden_neurons)   # Weights from input → hidden
b1 = np.random.rand(hidden_neurons)                  # Bias for hidden layer
w2 = np.random.rand(hidden_neurons, output_neurons)  # Weights from hidden → output
b2 = np.random.rand(output_neurons)                  # Bias for output layer

# Learning rate
lr = 0.1


def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of sigmoid for backpropagation"""
    return x * (1 - x)


epochs = 10000  

for epoch in range(epochs):
    # ---- Forward Propagation ----
    hidden_input = np.dot(x, w1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, w2) + b2
    predicted_output = sigmoid(final_input)

    # ---- Backpropagation ----
    error = y - predicted_output

    # Derivative for output layer
    d_output = error * sigmoid_derivative(predicted_output)

    # Derivative for hidden layer
    error_hidden = d_output.dot(w2.T)

    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # ---- Update weights and biases ----
    w2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0) * lr
    w1 += x.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0) * lr

  
    if epoch % 1000 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch {epoch}, Loss: {loss:.4f}")


print("\nFinal predicted outputs after training:")
for i in range(len(x)):
    print(f"Input: {x[i]} → Predicted Output: {predicted_output[i][0]:.4f}")
