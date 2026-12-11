---
applyTo: "**/{test,tests}/**/*"
---

# Test Development Instructions

These instructions apply to all test files in this repository.

# Primary Goal

Tests must provide confidence that observable behavior is correct and remains
correct during refactoring.

Tests should be:

- deterministic where practical
- independent
- understandable
- maintainable
- reproducible
- focused on observable behavior
- fast enough for their intended test level

Do not create tests solely to increase coverage statistics.

# General Testing Principles

- Test behavior rather than implementation details.
- Keep each test focused on one logical behavior.
- Use descriptive test names.
- Keep test setup as small as practical.
- Prefer explicit assertions.
- Include meaningful boundary and failure cases.
- Reproduce bugs with a failing regression test before fixing them where practical.
- Do not weaken assertions merely to make a test pass.
- Do not remove failing tests without understanding why they fail.
- Do not silently change expected values to match changed implementation behavior.

# Existing Test Infrastructure

Before creating or modifying tests, inspect the repository's existing test
infrastructure.

For Python this may include:

- `pytest`
- `unittest`
- `pytest.ini`
- `pyproject.toml`
- `conftest.py`

For C and C++ this may include:

- GoogleTest
- Catch2
- doctest
- CTest
- CMake test configuration

Use the framework already configured by the repository.

Do not introduce another test framework without a concrete reason.

# Test Structure

Prefer Arrange, Act, Assert when it improves readability.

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

Avoid excessive comments when the test is already self-explanatory.

# Test Naming

Test names should describe:

- the unit or behavior under test
- the relevant condition
- the expected outcome

Prefer:

```python
def test_create_sequences_rejects_negative_window_size():
    ...
```

over:

```python
def test_sequences_1():
    ...
```

For C++:

```cpp
TEST(SequenceGenerator, RejectsNegativeWindowSize)
{
    ...
}
```

# Unit Tests

Unit tests should:

- test one logical unit
- minimize external dependencies
- execute quickly
- remain deterministic
- cover relevant error paths
- verify important boundary conditions

Avoid unnecessary filesystem, network, database, or external-service access in
unit tests.

# Integration Tests

Use integration tests when behavior depends on interactions between components.

Examples include:

- preprocessing + sequence generation
- serialization + deserialization
- training pipeline configuration
- model loading + inference
- C/C++ library boundaries
- filesystem integration

Do not replace useful unit tests entirely with broad integration tests.

# Regression Tests

When fixing a bug:

1. reproduce the bug with a test where practical
2. verify the test fails for the expected reason
3. implement the fix
4. verify the regression test passes
5. run relevant existing tests

The test should describe the behavior that must not regress.

# Edge Cases

Consider relevant edge cases such as:

- empty input
- single-element input
- minimum valid size
- maximum supported size
- zero
- negative values
- duplicate values
- missing values
- NaN
- Inf
- invalid configuration
- malformed data
- unsupported values
- boundary timestamps
- empty sequences
- insufficient sequence history

Do not add meaningless edge-case tests when the input is impossible by contract.

# Floating-Point Tests

Do not compare floating-point results with exact equality unless exact equality
is guaranteed by the operation.

Prefer tolerance-based comparisons.

Python example:

```python
import pytest

assert result == pytest.approx(expected, rel=1e-6, abs=1e-9)
```

NumPy example:

```python
import numpy as np

np.testing.assert_allclose(
    actual,
    expected,
    rtol=1e-6,
    atol=1e-9,
)
```

C++ GoogleTest example:

```cpp
EXPECT_NEAR(actual, expected, 1e-9);
```

Choose tolerances based on numerical requirements.

Do not increase tolerances merely to hide numerical defects.

# Python Tests

For Python tests, follow the repository's Python testing conventions.

When pytest is configured, prefer pytest.

Use fixtures for reusable test setup when they improve clarity.

Example:

```python
import pytest


@pytest.fixture
def sample_measurements():
    return [1.0, 2.0, 3.0, 4.0]
```

Do not create complex fixture hierarchies for trivial setup.

# Exception Tests

Verify expected exceptions explicitly.

Example:

```python
import pytest


def test_create_sequences_rejects_zero_window_size():
    with pytest.raises(ValueError, match="window"):
        create_sequences(data=[1, 2, 3], window_size=0)
```

Do not merely verify that some exception occurred if the exception type is part
of the contract.

# C and C++ Tests

For C and C++ tests, use the framework already configured by the repository.

Potential frameworks include:

- GoogleTest
- Catch2
- doctest
- CTest

Example with GoogleTest:

```cpp
TEST(MeasurementBuffer, StartsEmpty)
{
    MeasurementBuffer buffer;

    EXPECT_TRUE(buffer.empty());
    EXPECT_EQ(buffer.size(), 0U);
}
```

Test externally observable behavior rather than private implementation details.

# C/C++ Memory Safety

For memory-sensitive C/C++ changes, consider testing with runtime analysis when
supported.

Relevant tools may include:

- AddressSanitizer
- UndefinedBehaviorSanitizer
- ThreadSanitizer
- Valgrind

Potential GCC/Clang options include:

```bash
-fsanitize=address
-fsanitize=undefined
```

For concurrency-sensitive code:

```bash
-fsanitize=thread
```

Do not claim sanitizer validation was performed unless it was actually
executed.

# Resource Lifetime Tests

Where relevant, verify behavior around:

- object construction
- destruction
- ownership transfer
- move operations
- copy operations
- failed initialization
- early returns
- exceptions
- resource cleanup

Pay particular attention to regression tests for:

- use-after-free
- double-free
- memory leaks
- dangling references
- invalid ownership transitions

# ML and Time-Series Tests

Machine-learning pipelines require tests beyond model training.

Prioritize deterministic tests for:

- train/validation/test splitting
- temporal ordering
- sequence generation
- window boundaries
- prediction horizon
- feature ordering
- target alignment
- preprocessing
- scaling
- missing-value handling
- tensor dimensions
- dtype handling
- inverse transformations
- training/inference consistency

# Time-Series Split Tests

Verify chronological boundaries explicitly.

Example:

```python
def test_time_series_split_preserves_chronological_order():
    train, validation, test = split_time_series(data)

    assert train.index.max() < validation.index.min()
    assert validation.index.max() < test.index.min()
```

For grouped measurements, verify group isolation where required.

Example:

```python
assert set(train["run_id"]).isdisjoint(test["run_id"])
```

# Data Leakage Tests

Data leakage is a critical ML defect.

Where practical, verify that preprocessing is fitted using training data only.

Test that validation or test samples do not influence:

- scalers
- normalization statistics
- imputers
- feature-selection parameters
- rolling statistics
- learned preprocessing state

Do not use the test dataset to determine expected training preprocessing.

# Sequence Generation Tests

For sliding-window generation, verify:

- number of generated samples
- sequence length
- feature count
- target position
- prediction horizon
- stride
- first generated sample
- last generated sample

Example:

```python
def test_sequence_shapes():
    X, y = create_sequences(
        data,
        sequence_length=100,
        prediction_horizon=10,
    )

    assert X.ndim == 3
    assert len(X) == len(y)
    assert X.shape[1] == 100
```

Do not only test tensor shape.

Also verify semantic alignment between input window and target.

# Target Alignment Tests

For a sequence:

```text
X[t-window+1 : t]
```

with prediction horizon:

```text
h
```

verify that the target corresponds exactly to:

```text
y[t+h]
```

Off-by-one errors in target alignment are high-priority defects.

# Tensor Shape Tests

Explicitly verify expected tensor dimensions.

For recurrent networks, a common format is:

```text
(batch, timesteps, features)
```

Example:

```python
assert X.ndim == 3
assert X.shape[1] == sequence_length
assert X.shape[2] == feature_count
```

Do not reshape data in tests merely to make model input accepted.

Tests should detect incorrect production tensor semantics.

# Feature Ordering Tests

When inference depends on feature ordering, test it explicitly.

Example:

```python
assert feature_names == [
    "speed",
    "distance",
    "acceleration",
]
```

This is especially important when training and inference are implemented
separately.

# Scaling Tests

Verify preprocessing behavior where relevant.

Examples:

- scaler is fitted on training data
- validation uses the training scaler
- test data uses the training scaler
- inference uses persisted preprocessing
- inverse transformation reconstructs expected values within tolerance

Do not fit a separate scaler in test assertions unless that is explicitly the
behavior under test.

# Training and Inference Consistency

Where practical, test that identical logical inputs receive identical
preprocessing during:

```text
training
```

and:

```text
inference
```

Test important metadata such as:

- feature order
- scaler parameters
- sequence length
- dtype
- input dimensions

# Neural-Network Tests

Do not rely on full model training for ordinary unit tests.

Prefer deterministic tests for:

- model input shape
- model output shape
- configuration
- layer compatibility
- serialization
- loading
- preprocessing
- inference pipeline

Full training belongs in integration, experiment, or system-level validation.

# Model Shape Tests

For example:

```python
model = create_model(
    sequence_length=100,
    feature_count=12,
)

assert model.input_shape == (None, 100, 12)
assert model.output_shape == (None, 1)
```

Adjust expectations to the actual framework and task.

# Small-Data Overfit Test

For debugging ML pipelines, a small-data overfit experiment can be useful.

It may help detect:

- target errors
- broken preprocessing
- incorrect loss configuration
- insufficient model capacity
- optimization problems

Do not make expensive small-data training tests part of the normal unit-test
suite unless they execute reliably and quickly.

# Randomness

Control random seeds where practical.

Possible sources include:

- Python `random`
- NumPy
- TensorFlow
- PyTorch
- randomized preprocessing
- randomized dataset sampling

Example:

```python
import random
import numpy as np

random.seed(42)
np.random.seed(42)
```

Framework-specific seeds may also be required.

Do not assume perfect reproducibility across:

- GPUs
- hardware platforms
- drivers
- framework versions

# Fixtures and Test Data

Prefer small, explicit synthetic datasets for unit tests.

Example:

```python
data = np.array([
    [1.0, 10.0],
    [2.0, 20.0],
    [3.0, 30.0],
    [4.0, 40.0],
])
```

Use realistic but minimal data that makes expected output easy to verify.

Do not use large production datasets for ordinary unit tests.

Do not include confidential or sensitive production data in test fixtures.

# Synthetic Test Data

Synthetic data is appropriate when the expected mathematical relationship is
known.

Example:

```python
x = np.arange(100, dtype=float)
y = 2.0 * x + 3.0
```

Use synthetic data to validate pipeline logic, not to claim production model
performance.

# Test Independence

Tests must not depend on execution order.

Each test should establish the state it requires.

Avoid dependencies such as:

```text
test_01 creates file
test_02 expects file from test_01
```

Prefer isolated temporary resources.

# Temporary Files

Use framework-provided temporary directories where possible.

With pytest:

```python
def test_model_metadata_roundtrip(tmp_path):
    path = tmp_path / "metadata.json"

    save_metadata(path, metadata)
    loaded = load_metadata(path)

    assert loaded == metadata
```

Do not write test artifacts into the repository tree unless explicitly
required.

# Mocking

Use mocks when they isolate expensive, slow, nondeterministic, or external
dependencies.

Suitable targets may include:

- REST APIs
- clocks
- external services
- hardware interfaces
- network calls

Do not mock the actual logic being tested.

Avoid excessive mocking that makes tests validate mock configuration instead
of application behavior.

# Property-Based Testing

Consider property-based testing for functions with large input spaces when the
project already uses an appropriate framework such as Hypothesis.

Examples include:

- parsers
- converters
- sequence generators
- numerical transformations

Do not introduce Hypothesis for trivial tests without a concrete benefit.

# Performance Tests

Do not mix normal unit tests with unstable microbenchmarks.

Performance validation should define:

- workload
- environment
- metric
- acceptable threshold

Do not fail ordinary unit tests on small timing fluctuations.

# Test Coverage

Coverage is a diagnostic tool, not the primary goal.

Prioritize meaningful coverage of:

- critical behavior
- changed code
- boundary conditions
- failure paths
- numerical transformations
- time-series boundaries
- preprocessing
- ownership-sensitive C/C++ code

Do not write meaningless assertions solely to increase coverage percentage.

# Test Anti-Patterns

Avoid:

- tests depending on execution order
- random tests without controlled seeds
- arbitrary `sleep()` calls for synchronization
- production data copied into unit tests
- network calls in ordinary unit tests
- assertions without meaningful expectations
- excessive mocking
- testing private implementation details unnecessarily
- duplicated test setup
- giant tests covering unrelated behavior
- changing expected results merely because implementation changed

# Test Failure Analysis

When a test fails:

1. Read the complete failure message.
2. Identify the first relevant failure.
3. Determine whether production code or test expectations are incorrect.
4. Reproduce the failure with the narrowest relevant test.
5. Fix the underlying issue.
6. Re-run the affected test.
7. Run related tests.
8. Expand validation when appropriate.

Do not automatically modify the test to match current implementation.

# Validation Order

Prefer narrow validation first.

For Python:

```bash
pytest tests/test_sequences.py
```

or a single test:

```bash
pytest tests/test_sequences.py::test_sequence_shapes
```

Then expand where appropriate:

```bash
pytest
```

For CMake/CTest projects:

```bash
cmake --build build
ctest --test-dir build
```

Use the repository's actual build and test configuration.

# Completion Requirements

When modifying tests, report:

- tests added
- tests changed
- behavior covered
- commands actually executed
- test results
- remaining untested risks

Never claim:

- tests passed
- coverage improved
- sanitizers passed
- model behavior was validated

unless the corresponding validation was actually executed.

# Test Safety Rules

Never:

- delete tests merely because they fail after a code change
- weaken assertions merely to obtain a passing test suite
- skip tests without documenting why
- hide nondeterministic failures with retries without investigating the cause
- use test data that leaks future information into ML training
- use test-set metrics for model selection
- fabricate test results
- fabricate ML evaluation results

# Philosophy

Prefer:

- behavior over implementation details
- deterministic tests over flaky tests
- small test data over production-scale fixtures
- explicit assertions over vague expectations
- regression tests over undocumented bug fixes
- meaningful coverage over coverage percentage
- temporal correctness over convenient random splitting
- reproducibility over one-off successful runs

A test suite should make refactoring safer, not merely make the coverage number
larger.