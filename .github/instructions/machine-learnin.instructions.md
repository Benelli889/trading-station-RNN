---
description: 'Apply to machine-learning and time-series code, data pipelines, training, evaluation, and inference.'
applyTo: '**/*.{py,m,mlx,ipynb,c,h,cc,cpp,cxx,hpp,hxx}'
---

# Repository Instructions

## Project Context

This repository contains software for machine-learning experiments and
time-series processing.

The primary model families include:

- RNN
- LSTM
- GRU
- bidirectional recurrent networks
- 1D convolutional neural networks
- hybrid CNN-RNN architectures

The repository may contain:

- Python model and training code
- C or C++ components
- data preprocessing
- sequence generation
- model evaluation
- inference code
- tests and experiment configuration

## General Working Rules

Before modifying code:

1. Inspect the relevant implementation.
2. Inspect associated tests.
3. Inspect project configuration and dependency files.
4. Understand public interfaces and callers.
5. Determine the configured language and framework versions.

Prefer small, focused, reviewable changes.

Do not modify unrelated files.

Preserve existing behavior unless a behavioral change is explicitly requested.

Do not claim that tests, builds, linters, training runs, or benchmarks passed
unless they were actually executed.

If validation cannot be executed, state exactly what remains unverified.

## Architecture

Maintain clear separation between:

- data loading
- data validation
- preprocessing
- feature engineering
- sequence generation
- model definition
- training
- evaluation
- inference
- persistence
- configuration

Keep framework-specific and infrastructure-specific code near system
boundaries.

Prefer explicit dependencies over hidden global state.

Avoid speculative abstractions and unnecessary design patterns.

## Python

Follow the Python version configured in `pyproject.toml`.

Prefer:

- clear type hints at public boundaries
- functions and modules when classes are unnecessary
- composition over inheritance
- `pathlib.Path` for filesystem paths
- context managers for resources
- specific exceptions
- explicit dependency injection

Do not introduce a new formatter, linter, type checker, test framework, or
dependency manager when the repository already has one configured.

Use existing tools such as Ruff, mypy, pyright, pytest, or coverage.py according
to the repository configuration.

## C and C++

Follow the language standard and compiler settings configured by the build
system.

Do not silently increase the required C or C++ standard.

Prioritize:

- defined behavior
- explicit ownership
- valid object lifetimes
- RAII in C++
- Rule of Zero where possible
- const correctness
- API and ABI compatibility
- memory and thread safety

Do not replace raw pointers until their ownership semantics are understood.

Do not introduce `std::shared_ptr` as the default ownership solution.

Respect embedded, real-time, allocation, exception, and RTTI constraints where
configured.

## Machine Learning and Time Series

Prevent:

- train/test leakage
- validation leakage
- target leakage
- look-ahead bias
- future information in causal predictions
- group leakage between measurement runs

Preserve temporal ordering for forecasting unless random sampling is explicitly
valid for the task.

Fit preprocessing only on allowed training data.

Use identical preprocessing for training and inference.

Keep validation data available for model selection and early stopping. Do not
use test data for hyperparameter tuning, checkpoint or architecture selection,
or other iterative decisions. Evaluate on the untouched test set only after
model selection is complete.

For causal forecasting, do not use bidirectional recurrence if the backward
pass consumes samples unavailable at prediction time. It can be appropriate
when the entire input window has already been observed before prediction;
assess streaming or per-timestep outputs separately.

Document the actual tensor dimensions and axis meanings for the selected
framework and model. This is a common layout, not a universal requirement:

```text
(batch, timesteps, features)
```

Do not reshape tensors merely to satisfy a model API without verifying the
semantics of each dimension.