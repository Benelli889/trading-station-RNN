---
applyTo: "**/*.py"
---

# Python Development Instructions

These instructions apply to all Python source files in this repository.

# General Principles

- Write clear, maintainable, testable, and idiomatic Python.
- Prefer simple solutions over unnecessary abstractions.
- Follow the Python version configured by the repository.
- Preserve existing behavior unless a behavioral change is explicitly requested.
- Keep changes focused on the requested task.
- Do not modify unrelated files.
- Follow existing project conventions before introducing new ones.

# Project Configuration

Before making significant Python changes, inspect relevant project configuration.

In particular, consider:

- `pyproject.toml`
- `requirements.txt`
- `requirements-dev.txt`
- lock files
- `pytest.ini`
- `tox.ini`
- `setup.cfg`
- Ruff configuration
- mypy configuration
- pyright configuration
- CI/CD workflows

Do not introduce a new formatter, linter, type checker, testing framework, or
dependency-management system if the repository already has one configured.

# Python Version

Use only language features supported by the Python version configured for the
project.

Do not silently increase the required Python version.

Prefer modern Python syntax when it is supported by the configured version and
improves readability.

# Code Style

Follow PEP 8 and the repository's configured formatter and linter.

Prefer:

- descriptive names
- small cohesive functions
- explicit control flow
- clear module boundaries
- minimal nesting
- early returns where they improve readability

Avoid:

- unnecessarily clever expressions
- deeply nested conditionals
- duplicated logic
- hidden side effects
- unnecessary global state
- speculative abstractions

If Ruff is configured, follow the repository's Ruff configuration rather than
introducing conflicting style rules.

# Functions

Prefer functions when behavior does not require persistent object state.

Functions should normally:

- have one clear responsibility
- have explicit inputs and outputs
- minimize hidden side effects
- use descriptive names
- remain independently testable where practical

Do not split functions solely to satisfy a line-count metric.

Extract functions when doing so improves:

- readability
- reuse
- testability
- separation of concerns

# Classes

Use classes when they represent:

- meaningful state
- domain concepts
- lifecycle management
- related behavior operating on shared state

Do not introduce classes merely to group unrelated functions.

Prefer composition over inheritance.

Avoid:

- deep inheritance hierarchies
- god classes
- unnecessary abstract base classes
- classes used only as namespaces
- one-implementation interfaces without a concrete architectural benefit

# Type Hints

Use type hints for:

- public functions
- public methods
- important internal boundaries
- complex data structures
- domain models

Example:

```python
def normalize(values: list[float]) -> list[float]:
    ...
```

Use the type checker already configured by the project, for example:

- mypy
- pyright

Do not introduce excessive typing that reduces readability without providing
meaningful safety.

# Data Structures

Prefer built-in Python types when they communicate intent sufficiently.

Consider appropriate use of:

- `dataclass`
- `Enum`
- `NamedTuple`
- `TypedDict`
- `Protocol`

Use `dataclass` for structured data objects when it improves clarity.

Use `Protocol` when structural typing provides a useful architectural boundary.

Do not create custom classes when a simple built-in structure communicates the
intent better.

# Paths and Files

Prefer `pathlib.Path` over manual string-based path manipulation.

Prefer:

```python
from pathlib import Path

config_path = Path("config") / "settings.json"
```

over:

```python
config_path = "config/" + "settings.json"
```

Use context managers for file access:

```python
with path.open("r", encoding="utf-8") as file:
    data = file.read()
```

Specify encoding explicitly for text files where appropriate.

# Resource Management

Use context managers where applicable.

Examples include:

- files
- database connections
- locks
- temporary resources

Ensure resources are released correctly when exceptions occur.

# Error Handling

Raise specific exceptions.

Prefer:

```python
raise ValueError("sequence_length must be greater than zero")
```

over generic exceptions such as:

```python
raise Exception("Invalid value")
```

Preserve useful error context.

Avoid broad exception handlers such as:

```python
try:
    ...
except Exception:
    pass
```

Broad exception handling is acceptable only at intentional application
boundaries when errors are handled, logged, or translated appropriately.

Never silently ignore unexpected exceptions.

# Input Validation

Validate external input at system boundaries.

Examples include:

- configuration files
- command-line arguments
- user input
- files
- network responses
- database results
- external API data

Do not repeatedly validate trusted internal data without a concrete reason.

# Dependencies

Prefer:

1. Python standard library
2. dependencies already used by the repository
3. new external dependencies only when justified

Before adding a dependency, determine whether the requirement can reasonably
be solved using an existing dependency or the standard library.

Do not add dependencies purely for trivial functionality.

# Imports

Keep imports explicit and organized.

Avoid wildcard imports:

```python
from module import *
```

Prefer:

```python
from module import ClassA, function_b
```

Avoid circular imports.

If circular imports occur, investigate module responsibilities before using
local imports as a workaround.

# Global State

Avoid mutable global state.

Prefer explicit dependencies passed through:

- function parameters
- constructors
- configuration objects

Module-level constants are acceptable.

Example:

```python
DEFAULT_SEQUENCE_LENGTH = 100
```

Avoid hidden mutable global configuration.

# Constants

Replace meaningful magic values with named constants when doing so improves
understanding.

Prefer:

```python
DEFAULT_BATCH_SIZE = 64
```

over repeated unexplained values:

```python
batch_size = 64
```

Do not create constants for obvious one-time values when doing so reduces
readability.

# Logging

Use the project's existing logging approach.

Prefer the standard `logging` module unless the project already uses another
logging framework.

Example:

```python
import logging

logger = logging.getLogger(__name__)

logger.info("Loaded %d samples", sample_count)
```

Avoid `print()` for persistent application diagnostics.

`print()` is acceptable for intentional CLI output or short development
scripts when consistent with the project.

Do not log:

- passwords
- tokens
- credentials
- private keys
- sensitive user data

# Docstrings

Add docstrings where they provide useful information.

Prioritize docstrings for:

- public modules
- public classes
- public functions
- complex algorithms
- non-obvious behavior

Explain:

- purpose
- important parameters
- return values
- exceptions
- important assumptions

Do not write docstrings that simply repeat the function name or obvious code.

# Comments

Use comments to explain why something is done, not merely what the code does.

Prefer self-explanatory code over excessive comments.

Remove obsolete comments when changing associated code.

# Testing

Use the testing framework already configured by the repository.

Prefer pytest when the project already uses pytest.

Tests should cover:

- expected behavior
- boundary conditions
- invalid input
- error paths
- regression scenarios for fixed bugs

Keep tests deterministic where practical.

Do not weaken or delete an existing test merely to make a code change pass.

If expected behavior intentionally changes, update the test and clearly identify
the behavioral change.

# Test Structure

Use descriptive test names.

Example:

```python
def test_create_sequences_rejects_negative_window_size():
    ...
```

Use Arrange, Act, Assert when it improves readability.

Example:

```python
def test_normalize_returns_zero_mean():
    # Arrange
    values = [1.0, 2.0, 3.0]

    # Act
    result = normalize(values)

    # Assert
    assert abs(sum(result) / len(result)) < 1e-12
```

# Numerical Code

For numerical Python code using libraries such as NumPy, pandas, TensorFlow, or
PyTorch:

- verify array and tensor shapes
- verify dtypes where relevant
- handle NaN and Inf explicitly when they indicate invalid data
- avoid unnecessary copies
- prefer vectorized operations when they remain readable
- document assumptions about dimensions

Do not reshape arrays or tensors merely to satisfy an API.

Preserve their semantic dimensions.

# Performance

Do not optimize without evidence.

For performance-sensitive code:

1. identify the actual bottleneck
2. measure it
3. optimize the relevant operation
4. validate correctness
5. measure again

Prefer algorithmic improvements over micro-optimizations.

For large numerical datasets, consider:

- vectorization
- memory allocation
- unnecessary copies
- data types
- batching

Do not sacrifice correctness or maintainability for speculative performance.

# Security

Never hard-code or commit:

- passwords
- API tokens
- access tokens
- private keys
- credentials
- secrets

Use the project's established configuration or secret-management approach.

Treat external input as untrusted until validated.

Avoid unsafe deserialization of untrusted data.

# Refactoring

When refactoring Python code:

1. Understand current behavior.
2. Inspect relevant callers and tests.
3. Establish a test baseline where possible.
4. Make one coherent change at a time.
5. Preserve public behavior unless explicitly requested otherwise.
6. Run relevant tests after the change.
7. Run configured linting and type-checking tools where appropriate.

Do not combine unrelated cleanup with functional changes.

# Quality Tools

Use the tools already configured by the repository.

Typical commands may include:

```bash
ruff check .
```

```bash
ruff format --check .
```

```bash
pytest
```

```bash
mypy .
```

or:

```bash
pyright
```

Only execute commands appropriate to the actual repository configuration.

Do not claim a check passed unless it was actually executed.

# Validation

After modifying Python code, run the narrowest relevant validation first.

For example:

```bash
pytest tests/test_sequences.py
```

Then expand validation when appropriate:

```bash
pytest
ruff check .
```

If validation cannot be executed, state exactly what remains unverified.

# Machine Learning Boundary

General Python coding rules apply to machine-learning code as well.

Detailed rules regarding:

- RNN
- LSTM
- GRU
- CNN
- bidirectional recurrent networks
- time-series splitting
- data leakage
- sequence generation
- training
- evaluation
- inference

belong to the repository's dedicated ML/time-series instructions.

Do not duplicate specialized ML architecture rules here.

# Completion Requirements

When modifying Python code, report:

- files changed
- important implementation decisions
- tests actually executed
- linting or type-checking actually executed
- validation results
- remaining risks or unverified behavior

Never fabricate validation results.