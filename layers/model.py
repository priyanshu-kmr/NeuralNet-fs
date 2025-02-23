import numpy as np
from tqdm import tqdm


class Model:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def forward_propagation(self, X):
        for layer in self.layers:
            X = layer.forward_propagation(X)
        return X

    def back_propagation(self, Y, alpha):
        output_layer = self.layers[-1]
        dA_prev = output_layer.back_propagation(dA=None, alpha=alpha, Y=Y, output_layer=True)

        for layer in reversed(self.layers[:-1]):
            dA_prev = layer.back_propagation(dA_prev, alpha=alpha)

    def compute_loss(self, Y_pred, Y_true):
        m = Y_true.shape[0]
        Y_pred = np.clip(Y_pred, 1e-12, 1.0 - 1e-12)
        loss = -np.sum(Y_true * np.log(Y_pred)) / m
        return loss

    def compute_accuracy(self, Y_pred, Y_true):
        preds = np.argmax(Y_pred, axis=1)
        true_values = np.argmax(Y_true, axis=1)
        return np.mean(preds == true_values)

    def predict(self, X):
        Y_pred = self.forward_propagation(X)
        return np.argmax(Y_pred, axis=1)

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        epochs: int,
        alpha: float,
        batch_size: int = 32,
        frequency: int = 100,
        X_val=None,
        Y_val=None,
    ):
        self.history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        m = X_train.shape[0]
        num_batches = m // batch_size

        for e in tqdm(range(epochs)):
            permutation = np.random.permutation(m)
            X_shuffled = X_train[permutation]
            Y_shuffled = Y_train[permutation]

            epoch_loss = 0.0
            epoch_accuracy = 0.0

            for b in range(num_batches):
                start_idx = b * batch_size
                end_idx = start_idx + batch_size

                X_batch = X_shuffled[start_idx:end_idx]
                Y_batch = Y_shuffled[start_idx:end_idx]

                Y_pred = self.forward_propagation(X_batch)
                batch_loss = self.compute_loss(Y_pred, Y_batch)
                batch_accuracy = self.compute_accuracy(Y_pred, Y_batch)

                epoch_loss += batch_loss
                epoch_accuracy += batch_accuracy

                self.back_propagation(Y_batch, alpha)

            avg_loss = epoch_loss / num_batches
            avg_accuracy = epoch_accuracy / num_batches
            self.history["loss"].append(avg_loss)
            self.history["accuracy"].append(avg_accuracy)

            if (X_val is not None) and (Y_val is not None):
                val_pred = self.forward_propagation(X_val)
                val_loss = self.compute_loss(val_pred, Y_val)
                val_accuracy = self.compute_accuracy(val_pred, Y_val)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_accuracy)

                if (e % frequency) == 0:
                    print(
                        f"Epoch {e} - loss: {avg_loss:.9f} - accuracy: {avg_accuracy:.4f} "
                        f"- val_loss: {val_loss:.9f} - val_accuracy: {val_accuracy:.4f}"
                    )
            else:
                if (e % frequency) == 0:
                    print(f"Epoch {e} loss: {avg_loss:.9f} - accuracy: {avg_accuracy:.9f}")

    def save_model(self, path="weights.npy"):
        weights = []
        for layer in self.layers:
            if hasattr(layer, "W"):
                layer_params = {"W": layer.W, "b": layer.b}
                weights.append(layer_params)
            else:
                weights.append(None)
        np.save(path, np.array(weights, dtype=object))

    def load_model(self, path="weights.npy"):
        weights = np.load(path, allow_pickle=True)
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "W") and weights[i] is not None:
                layer.W = weights[i]["W"]
                layer.b = weights[i]["b"]

    def model_test(self, X_test):
        Y_pred = self.forward_propagation(X_test)
        return np.argmax(Y_pred, axis=1)
