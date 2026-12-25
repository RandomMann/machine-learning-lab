# Machine Learning Lab

## Motivation

I built this project to bridge the gap between my mathematical background and practical programming skills, and to develop a foundation for machine learning and computational research in engineering and robotics.

I disabled AI code completion during independent coding exercises to develop my own problem-solving skills. As this is a learning project, I kept code comments minimal and focused on hands-on implementation.

## Approach

I progressed from implementing algorithms from scratch to using PyTorch, focusing on understanding the mathematics, data flow, and training process rather than treating models as black boxes.

| Module | Focus |
| --- | --- |
| [Python](01_python_fundamentals/) | Data structures, functions, classes, debugging, and linear regression from scratch |
| [NumPy](02_numpy/) | Matrix operations, broadcasting, and data preprocessing |
| [PyTorch](03_pytorch/) | Autograd, gradient descent, optimizers, and mini-batch training |
| [Neural Networks](04_neural_networks/) | Forward propagation, manual backpropagation, MLP training, modular design, and evaluation |

## Final Experiment

The [final implementation](04_neural_networks/nn_05/) predicts sound pressure levels using the Airfoil Self-Noise dataset (1,503 samples, 5 input features).

- Architecture: Linear(5, 8) → ReLU → Linear(8, 1)
- Training: SGD, learning rate 0.001, batch size 32, 1,000 epochs
- Evaluation: 80/20 train/test split, with feature standardization based only on training data
- Structure: separate modules for data processing, model, training, evaluation, and visualization

| Metric | MSE |
| --- | ---: |
| Training | 18.6323 |
| Test | 18.7521 |

Results are from one training run; model initialization and batch order may affect subsequent runs.

## Run

From the repository root:

```bash
python -m pip install numpy torch matplotlib scikit-learn
python 04_neural_networks/nn_05/main.py
```

**Status:** Completed as a foundational learning project.

[MIT License](LICENSE)
