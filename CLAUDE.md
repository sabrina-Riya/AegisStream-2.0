# AegisStream — Engineering Instructions

## Objective

Build a reproducible streaming machine learning
system using the original UCI electricity
consumption dataset.

## Data integrity

- Use the original UCI dataset.
- Never fabricate real observations.
- Never fabricate results or test outputs.
- Preserve the original raw dataset.
- Document every preprocessing decision.
- Clearly label controlled synthetic disturbances.
- Keep artificial experiments separate from
  natural historical-data experiments.

## Engineering standards

- Use modular Python code.
- Use meaningful function and variable names.
- Add type hints where useful.
- Write unit tests.
- Write integration tests where appropriate.
- Validate inputs and outputs.
- Handle errors explicitly.
- Avoid unnecessary dependencies.
- Keep configuration separate from implementation.

## Machine learning standards

- Use chronological train/validation/test splits.
- Prevent target leakage.
- Fit preprocessing only on training data.
- Compare against simple baselines.
- Report actual experimental results.
- Do not claim an improvement without evidence.

## Development workflow

Before implementing a task:

1. Inspect existing files.
2. Explain the proposed design.
3. Identify files that need changing.
4. Identify possible risks.
5. Wait for approval before large changes.

After implementation:

1. Show changed files.
2. Run relevant tests.
3. Show actual commands and outputs.
4. Explain what was implemented.
5. Identify limitations and unresolved issues.

## Research integrity

- Never invent citations.
- Never invent findings.
- Distinguish hypotheses from measured results.
- Do not claim real-world deployment.
- Do not claim guarantees without checking assumptions.
- Record negative and inconclusive results.

## Important

Build one component at a time.

Do not implement the complete project in
a single operation.
