# AGENTS.md

## Repository Purpose

This repository contains software for time-series analysis and machine-learning
experiments using neural-network architectures such as:

- RNN
- LSTM
- GRU
- bidirectional recurrent networks
- CNN / Conv1D
- hybrid CNN-RNN architectures

The repository may contain Python model and training code as well as C/C++
components for preprocessing, signal processing, performance-critical
operations, or inference.

The primary goals are:

- correctness
- reproducibility
- maintainability
- testability
- data integrity
- prevention of data leakage
- reliable training and inference
- clear architecture
- controlled technical debt

## Repository Instructions

Before making changes:

1. Inspect the relevant source files.
2. Inspect associated tests.
3. Inspect relevant configuration and build files.
4. Understand callers and dependencies.
5. Understand current behavior before modifying it.
6. Identify the configured language, framework, and tool versions.

Prefer small, focused, reviewable changes.

Do not modify unrelated files.

Preserve existing behavior unless the requested task explicitly requires a
behavior change.

## Project Configuration

Treat repository configuration as the source of truth.

For Python, inspect where relevant:

- `pyproject.toml`
- dependency and lock files
- pytest configuration
- Ruff configuration
- mypy or pyright configuration

For C and C++, inspect where relevant:

- `CMakeLists.txt`
- `CMakePresets.json`
- toolchain files
- `.clang-format`
- `.clang-tidy`
- compiler configuration

Also inspect:

- CI/CD workflows
- repository documentation
- existing test infrastructure

Do not replace established tools or conventions without a concrete reason.

## Python

For Python code:

- follow the Python version configured by the project
- follow existing Ruff configuration
- follow existing type-checking configuration
- use pytest when pytest is the established test framework
- prefer simple, idiomatic Python
- use type hints at important boundaries
- prefer functions over unnecessary classes
- prefer composition over inheritance
- use `pathlib.Path` for filesystem paths where appropriate
- use context managers for resources
- avoid unnecessary mutable global state
- raise specific exceptions

Do not add external dependencies when the standard library or an existing
dependency provides an adequate solution.

## C and C++

For C and C++ code:

- follow the configured language standard
- preserve defined behavior
- make ownership and lifetime explicit
- prefer RAII in C++
- prefer the Rule of Zero where possible
- preserve API and ABI compatibility where required
- avoid unnecessary dynamic allocation
- respect embedded and real-time constraints
- do not introduce exceptions or RTTI when the project intentionally disables
  them

Before replacing raw pointers, determine whether they represent:

- ownership
- optional non-owning access
- required non-owning access
- arrays
- hardware access
- external API boundaries

Do not use `std::shared_ptr` as a default ownership solution.

## Machine Learning and Time Series

Correct data preparation has higher priority than model complexity.

For time-series and ML code:

- preserve chronological ordering where required
- prevent train/validation/test leakage
- prevent target leakage
- prevent look-ahead bias
- prevent group leakage between measurement runs
- fit preprocessing only on allowed training data
- use identical preprocessing for training and inference
- preserve feature ordering
- preserve target semantics
- validate tensor shapes
- keep test data untouched during model selection

A typical recurrent-network input has the form:

```text
(batch, timesteps, features)
```

Do not reshape data merely to satisfy a model API without verifying the
semantics of each dimension.

## Causality

For forecasting, determine what information is actually available at prediction
time.

Do not use future information in causal predictions.

Bidirectional models such as:

- BiRNN
- BiLSTM
- BiGRU

must not be used for causal future forecasting when the backward direction
exposes information unavailable during real-world inference.

They may be appropriate for offline sequence analysis when the complete
sequence is available.

## Model Selection

Do not automatically prefer LSTM because the repository focuses on LSTM.

Consider appropriate alternatives including:

- persistence baseline
- linear models
- RNN
- LSTM
- GRU
- Conv1D
- BiLSTM
- BiGRU
- CNN-LSTM
- CNN-GRU

Prefer the simplest architecture that satisfies the actual requirements.

Compare models only under sufficiently equivalent experimental conditions.

Relevant factors include:

- dataset split
- preprocessing
- feature set
- sequence length
- prediction horizon
- loss function
- evaluation metrics
- random seed

Never fabricate model metrics.

## ML Experiment Reproducibility

Where practical, record or configure:

- dataset version
- feature configuration
- target definition
- train/validation/test split
- sequence length
- prediction horizon
- preprocessing
- random seeds
- model configuration
- optimizer
- learning rate
- batch size
- epochs
- framework version
- model artifacts

Avoid hidden experiment configuration inside implementation code.

## Training and Inference

Training and inference must use compatible:

- feature ordering
- preprocessing
- scaling
- sequence length
- dtype
- input dimensions
- model configuration

Persist preprocessing state when inference depends on it.

Examples include:

- scalers
- encoders
- feature names
- sequence length
- normalization parameters

Do not fit new preprocessing objects during production inference.

## Testing

Before completing a code change, run the narrowest relevant tests where
possible.

For Python, this may include:

```bash
pytest tests/test_sequences.py
```

followed by broader validation:

```bash
pytest
```

For CMake-based C/C++ projects, this may include:

```bash
cmake --build build
ctest --test-dir build
```

Use commands appropriate to the actual repository configuration.

Do not assume these commands are valid before inspecting the project.

## ML Testing

Prioritize deterministic tests for:

- chronological splitting
- sequence generation
- window boundaries
- prediction horizon
- feature ordering
- target alignment
- preprocessing
- scaling
- tensor dimensions
- inverse transformations
- training/inference consistency

An ML pipeline that successfully trains is not necessarily correct.

Training success must not replace pipeline tests.

## Quality Checks

Use quality tools already configured by the repository.

Potential Python tools include:

- Ruff
- pytest
- mypy
- pyright
- coverage.py

Potential C/C++ tools include:

- compiler warnings
- clang-format
- clang-tidy
- cppcheck
- AddressSanitizer
- UndefinedBehaviorSanitizer
- ThreadSanitizer

Do not introduce or run every tool automatically.

Use tools relevant to the affected code and supported by the project.

## Validation Integrity

Never claim that a:

- build succeeded
- test passed
- linter passed
- type checker passed
- static analyzer passed
- sanitizer passed
- benchmark improved
- training run completed
- model achieved a metric

unless the corresponding validation was actually executed and produced that
result.

If validation cannot be executed, state exactly what remains unverified.

## Security

Never commit:

- passwords
- API tokens
- access tokens
- private keys
- credentials
- secrets
- confidential production data

Validate untrusted external input.

For C and C++, treat potential memory corruption as a high-priority issue.

For ML code, treat data leakage and incorrect evaluation as high-priority
correctness issues.

## Refactoring

When refactoring:

1. Establish current behavior.
2. Inspect relevant tests.
3. Identify affected interfaces.
4. Assess compatibility risks.
5. Add characterization tests where necessary.
6. Make one coherent change at a time.
7. Run relevant validation.
8. Document remaining risks.

Avoid combining unrelated:

- feature development
- refactoring
- formatting
- dependency updates
- model changes

in the same change unless necessary.

## Scope Control

Do not:

- rewrite working modules without evidence that a rewrite is needed
- introduce abstractions for hypothetical future requirements
- add dependencies without justification
- change public APIs silently
- change data formats silently
- change dataset splits silently
- change ML preprocessing silently
- change feature semantics silently
- change model architecture silently
- optimize without evidence
- bypass tests or quality gates

Prefer the smallest coherent solution.

## Documentation

Update documentation when changes affect:

- public APIs
- configuration
- build procedures
- training procedures
- model inputs
- model outputs
- preprocessing
- deployment or inference behavior

Use Architecture Decision Records for significant architectural decisions when
appropriate.

Do not create ADRs for routine implementation details.

## Completion Report

After modifying code, summarize:

### Changed Files

List files actually changed.

### Key Decisions

Describe important technical or architectural decisions.

### Validation Performed

List only commands and validations actually executed.

### Results

Report actual results.

### Remaining Risks

Identify:

- untested behavior
- unsupported platforms
- unresolved compatibility issues
- ML reproducibility limitations
- missing validation

Keep the report concise when no significant risks remain.

## Repository Philosophy

Prefer:

- correctness over cleverness
- simple solutions over unnecessary abstraction
- evidence over assumptions
- tests over confidence
- explicit dependencies over hidden state
- reproducible experiments over one-off results
- controlled changes over broad rewrites
- measured performance over speculative optimization
- correct data over sophisticated models

For machine-learning code:

> A sophisticated neural network trained or evaluated on incorrectly prepared
> data is worse than a simple model evaluated correctly.