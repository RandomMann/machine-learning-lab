# machine-learning-lab

Hands-on implementations and experiments in machine learning and deep learning.

The current chapter covers core Python, model evaluation, and single-feature linear regression from scratch.

## Project structure

```text
machine-learning-lab/
├── 01_python_fundamentals/  # Exercises, runnable examples, and helper modules
├── README.md
└── LICENSE
```

## Run the examples

The examples use Python 3 and require no third-party packages. Run these commands from the repository root.

```bash
python3 01_python_fundamentals/main.py
python3 01_python_fundamentals/experiment_analysis.py
python3 01_python_fundamentals/linear_regression.py
```

- `main.py` imports `metrics.py` and prints the minimum, maximum, and average loss, along with the improvement from the first value to the last.
- `experiment_analysis.py` imports `analysis.py` and reports the final validation–training loss gap and the epoch with the lowest validation loss for each model.
- `linear_regression.py` fits a model with gradient descent and prints the learned weight and bias, the first and last training losses, and the number of epochs recorded.

## Exercise index

| Topic | Files |
| --- | --- |
| Lists, tuples, and sets | [`list_operations.py`](01_python_fundamentals/list_operations.py), [`tuple_set_operations.py`](01_python_fundamentals/tuple_set_operations.py) |
| Dictionaries | [`dictionaries.py`](01_python_fundamentals/dictionaries.py), [`nested_dictionaries.py`](01_python_fundamentals/nested_dictionaries.py), [`dictionary_review.py`](01_python_fundamentals/dictionary_review.py) |
| Data structure review and copying | [`data_structure_review.py`](01_python_fundamentals/data_structure_review.py), [`reference_copy.py`](01_python_fundamentals/reference_copy.py) |
| Functions and loss metrics | [`function_operations.py`](01_python_fundamentals/function_operations.py), [`main.py`](01_python_fundamentals/main.py), [`metrics.py`](01_python_fundamentals/metrics.py) |
| Experiment analysis and model selection | [`experiment_analysis.py`](01_python_fundamentals/experiment_analysis.py), [`analysis.py`](01_python_fundamentals/analysis.py), [`debug_experiments.py`](01_python_fundamentals/debug_experiments.py), [`model_selection.py`](01_python_fundamentals/model_selection.py) |
| Linear regression from scratch | [`linear_regression.py`](01_python_fundamentals/linear_regression.py) |

## License

Released under the MIT License. See [LICENSE](LICENSE).
