# About This Project
This project implements dense layer and a convolutional layer from scratch using only numpy and uses the EMNSIT dataset to train a CNN model for handwritten character reconginition. All the training code can be found in `CNN_EMNIST.ipynb` and the implementiation is in the `layers/` folder.

## Project Structure

- `CNN_EMNIST.ipynb`: training workflow, dataset paths, DataGenerator, plots, evaluation
- `layers/`: reusable core ML library code
	- `activations.py`: implements `ReLU`, `ReLU_derivative`, `softmax`
	- `base.py`: abstract class for  `Layer` 
	- `dense.py`: Dense layer + forward and backward propagation
	- `flatten.py`: Flatten layer
	- `convolution.py`: Convolution layer with im2col and backpropagation
	- `model.py`: Sequential-style model class


## What Is Implemented

### Core Layers and Math

- ReLU and softmax activations
- Dense layer with He initialization
- Convolution layer with:
	- configurable filters, kernel size, stride, padding
	- im2col-based forward pass
	- backward propagation to update `W`, `b`, and previous-layer gradients
- Flatten layer to bridge conv output to dense input

### Model Construction 

`Model` class supports:
- `add(layer)`
- `forward_propagation(X)`
- `back_propagation(Y, alpha)`
- `compute_loss` (cross-entropy)
- `compute_accuracy`
- `fit(...)` with mini-batch gradient descent and optional validation
- `predict(X)`
- `save_model(path)` / `load_model(path)`

## Example implementation details
- In this repo ```CNN_EMNIST.ipynb``` demonstrates a simple CNN architecture for EMNIST classification.
- The notebook includes data loading, preprocessing, model building, training, and evaluation steps.

## Expected Dataset Format

For the current notebook pipeline:

1. CSV with no header
2. First column = class label (integer)
3. Remaining columns = flattened pixels
4. Default image size = `28x28` (784 feature columns)


