# Machine Learning Lab

Hands-on implementations and experiments in Python, numerical computing, machine learning, and deep learning. The project progresses from basic programming and linear regression from scratch to PyTorch and neural networks, with an emphasis on understanding the mathematics behind the algorithms and implementing them independently.

## Project structure

```text
machine-learning-lab/
├── 01_python_fundamentals/
│   └── data/
│       └── airfoil_self_noise.dat
├── 02_numpy/
├── 03_pytorch/
├── 04_neural_networks/
├── README.md
└── LICENSE
```

## Learning modules

| Module | Topics | Status |
| --- | --- | --- |
| [01 — Python Fundamentals](01_python_fundamentals/) | Data structures, functions, classes, references and copying, file I/O, debugging, loss metrics, linear regression from scratch | Implemented |
| [02 — NumPy](02_numpy/) | Arrays, indexing, reshaping, broadcasting, data preprocessing, memory management | Implemented |
| [03 — PyTorch](03_pytorch/) | Tensors, autograd, manual gradient descent, optimizers, linear layers, datasets, mini-batch training | Implemented |
| [04 — Neural Networks](04_neural_networks/) | Multilayer perceptron (MLP), ReLU, forward propagation, manual backpropagation | In progress |

## Key implementations

### 01 — Python Fundamentals

- [Data structures and references](01_python_fundamentals/data_structure_review.py)
- [Functions and loss metrics](01_python_fundamentals/metrics.py)
- [Object-oriented programming](01_python_fundamentals/battery_class_practice.py)
- [Experiment analysis](01_python_fundamentals/experiment_analysis.py)
- [Linear regression from scratch](01_python_fundamentals/linear_regression.py)

### 02 — NumPy

- [Array basics](02_numpy/array_basics.py)
- [Data preprocessing](02_numpy/data_preprocessing.py)
- [Memory management](02_numpy/memory_management.py)

### 03 — PyTorch

| Implementation | Script |
| --- | --- |
| Tensor fundamentals | [tensor_basic.py](03_pytorch/tensor_basic.py) |
| Linear regression forward pass | [linear_regression_forward.py](03_pytorch/linear_regression_forward.py) |
| Automatic differentiation | [linear_regression_autograd.py](03_pytorch/linear_regression_autograd.py) |
| Manual parameter updates | [linear_regression_gradient_descent.py](03_pytorch/linear_regression_gradient_descent.py) |
| SGD optimizer | [linear_regression_optimizer.py](03_pytorch/linear_regression_optimizer.py) |
| Linear layers and MSE loss | [linear_regression_nn.py](03_pytorch/linear_regression_nn.py) |
| Dataset and DataLoader | [dataloader_basic.py](03_pytorch/dataloader_basic.py) |
| Mini-batch training and loss visualization | [linear_regression_minibatch.py](03_pytorch/linear_regression_minibatch.py) |

### 04 — Neural Networks

The current MLP is a regression model with the following architecture:

```text
Input (5 features)
    ↓
Linear(5, 8)
    ↓
ReLU
    ↓
Linear(8, 1)
    ↓
Predicted target
    ↓
MSE Loss
```

- [Forward propagation](04_neural_networks/nn_01_forward_propagation.py): implemented.
- [Manual backpropagation](04_neural_networks/nn_02_backpropagation.py): work in progress. The output-layer weight and bias gradients are implemented; propagation through the output layer and ReLU to the first linear layer remains unfinished.

## Dataset

The NumPy and PyTorch experiments use the [Airfoil Self-Noise dataset](01_python_fundamentals/data/airfoil_self_noise.dat), containing 1,503 samples with five input features and one continuous target (scaled sound pressure level). Input features are standardized before model training.

The current examples use the full dataset for learning and experimentation; independent test-set evaluation is not yet implemented in the neural network experiments.

## Requirements

- Python 3
- NumPy
- PyTorch
- Matplotlib

Install the dependencies in your Python environment:

```bash
python -m pip install numpy torch matplotlib
```

## Running the examples

Run the scripts from the repository root so that the relative dataset paths resolve correctly.

```bash
python 01_python_fundamentals/linear_regression.py
python 02_numpy/data_preprocessing.py
python 03_pytorch/linear_regression_minibatch.py
python 04_neural_networks/nn_01_forward_propagation.py
```

The mini-batch example displays the training loss curve. The manual backpropagation script is currently incomplete and is not included in the runnable examples above.

## Roadmap

- [x] Python programming fundamentals
- [x] NumPy and numerical data preprocessing
- [x] Linear regression from scratch
- [x] PyTorch tensors and automatic differentiation
- [x] Gradient descent, optimizers, and mini-batch training
- [x] MLP forward propagation
- [ ] Complete manual backpropagation and compare gradients with autograd
- [ ] Implement a complete MLP training loop using `nn.Module`
- [ ] Introduce training/validation/test splits and evaluate generalization
- [ ] Compare linear and nonlinear regression models
- [ ] Apply deep learning to practical engineering and robotics projects

## License

Released under the MIT License. See [LICENSE](LICENSE).
