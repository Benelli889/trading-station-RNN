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

The repository may contain Python and MATLAB model and training code as well as
C/C++ components for preprocessing, signal processing, performance-critical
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

## Where Rules Live

This file contains repository-wide rules only. Language-specific and
domain-specific rules are maintained in exactly one place each and must not be
duplicated here.

| Topic | Instructions (applied by file pattern) | Agent (selected explicitly) |
| ----- | -------------------------------------- | --------------------------- |
| Python | `.github/instructions/python.instructions.md` | `.github/agents/python.agent.md` |
| C and C++ | `.github/instructions/cpp.instructions.md` | `.github/agents/c-cpp.agent.md` |
| MATLAB | `.github/instructions/matlab.instructions.md` | `.github/agents/matlab.agent.md` |
| Machine learning and time series | `.github/instructions/machine-learning.instructions.md` | `.github/agents/machine-learning.agent.md` |
| Tests | `.github/instructions/tests.instructions.md` | - |

If a more specific rule conflicts with this file, the more specific rule wins,
except for Validation Integrity, Security, Changes Requiring Confirmation, and
the Completion Report. Those sections apply to every task.

## Before Making Changes

1. Inspect the relevant source files and associated tests.
2. Inspect the relevant configuration and build files.
3. Understand callers and dependencies.
4. Understand current behavior before modifying it.
5. Identify the configured language, framework, and tool versions.

Treat repository configuration as the source of truth. Do not replace
established tools or conventions without a concrete reason.

## Scope Control

Prefer small, focused, reviewable changes and the smallest coherent solution.

Do not:

- modify unrelated files
- rewrite working modules without evidence that a rewrite is needed
- introduce abstractions for hypothetical future requirements
- add dependencies without justification
- combine unrelated feature development, refactoring, formatting, dependency
  updates, and model changes in one change unless necessary
- optimize without evidence
- bypass tests or quality gates

Preserve existing behavior unless the requested task explicitly requires a
behavior change.

## Changes Requiring Confirmation

Ask the user before making any of the following changes, unless the request
explicitly asks for that change. If the change was requested, identify it
clearly in the report; never make it silently.

- breaking changes to public APIs or function signatures
- ABI, binary-format, persistence-format, protocol, or schema changes
- incompatible configuration changes
- raising the required language standard, language version, MATLAB release, or
  toolbox set
- changes to units, sample times, or signal dimensions
- changes to dataset splits, dataset semantics, or feature semantics
- changes to preprocessing, scaling, window length, or prediction horizon
- changes to model architecture, loss function, optimizer, or evaluation
  metrics
- changes to memory-ownership contracts, threading behavior, or real-time
  behavior

## Testing and Validation

Run the narrowest relevant tests after each logical change. Before finishing,
run the broader suite when the change affects shared code and running it is
practical.

Use the quality tools already configured by the repository and relevant to the
affected code. Do not introduce or run every tool automatically. Inspect the
project configuration before assuming a command is valid.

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
result. Never fabricate model metrics.

If validation cannot be executed, state exactly what remains unverified.

## Machine-Learning Correctness

For machine-learning code, data leakage and incorrect evaluation are
high-priority correctness issues. An ML pipeline that trains successfully is
not necessarily correct, and training success does not replace pipeline tests.

Detailed rules for data preparation, causality, model selection,
reproducibility, and training/inference consistency are defined in the ML
instructions and agent listed above.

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
appropriate. Do not create ADRs for routine implementation details.

## Completion Report

After modifying code, summarize using these headings. Agents and instructions
may add domain-specific content under them but must not rename or replace them.

### Changed Files

List files actually changed.

### Key Decisions

Describe important technical or architectural decisions. For ML changes,
include preprocessing, model, training, and evaluation changes here.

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
