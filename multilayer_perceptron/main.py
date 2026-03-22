from src.utils.activation_functions import ReLU, Softmax
from src.optimizer import SGDMomentumOptimizer
from src.mlp_network import MLPNetwork
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from src.utils.loss_functions import categorical_crossentropy


# Load the MNIST dataset (digits version from scikit-learn)
digits = load_digits()
X = digits.data  # Features (8x8 images flattened into vectors)
y = digits.target  # Labels (0-9)

# Normalize the input data to [0, 1]
X = X / 255.0

# One-hot encode the labels
encoder = OneHotEncoder(categories="auto", sparse_output=False)
y_one_hot = encoder.fit_transform(y.reshape(-1, 1))

# Split the data into training, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_one_hot, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# Create the optimizer and network
optimizer = SGDMomentumOptimizer(learning_rate=0.1, momentum=0.9)
network = MLPNetwork(optimizer)

# Add layers
network.add_layer(
    n_inputs=64, n_neurons=64, activation=ReLU()
)  # 64 inputs (8x8 pixels)

network.add_layer(
    n_inputs=64, n_neurons=32, activation=ReLU()
)  # 32 neurons in the hidden layer

network.add_layer(
    n_inputs=32, n_neurons=10, activation=Softmax()
)  # 10 outputs (digits 0-9)

print(f"Accuracy: {network.get_accuracy(X_test, y_test)}")
for layer in network.layers:
    print(f'w: {layer._weights.mean()}')

e = network.train(X_train, y_train, categorical_crossentropy, 32, X_val=X_val, y_val=y_val)
print(e)

print(f"Accuracy: {network.get_accuracy(X_test, y_test)}")
for layer in network.layers:
    print(f'w: {layer._weights.mean()}, g: {layer._d_weights.mean()}')
