# ADR-001: Name the model TEEKSHA

**Status:** Accepted
**Date:** 2026-11-30
**Deciders:** project maintainer

## Context
The project is building an independently implemented, decoder-only Transformer language
model (~50M–100M parameters) optimized for math, coding logic, and general problem solving.
The model previously had no name. A name is needed for the README, checkpoints, the Modal
app, and the inference endpoint so the model can be referenced consistently across docs,
code, and deployments.

## Decision
Name the model **TEEKSHA**.

- **TEEK** = small yet efficient (reflects the 50M–100M parameter target and cost-controlled
  T4-default training).
- **SHA** = the binary stuff (reflects the model operating on tokens/bits, and the
  SHA-family connotation of compact, deterministic outputs).

## Options considered

### Option A: Keep the model unnamed ("custom-llm")
| Dimension | Assessment |
|---|---|
| Complexity | Low — no change |
| Cost | None |
| Scalability | N/A |
| Team familiarity | N/A |

**Pros:** No decision fatigue, no risk of a poor name.
**Cons:** No handle for referencing the model in docs, checkpoints, or endpoints; harder
to discuss or brand the project.

### Option B: Name the model TEEKSHA (accepted)
| Dimension | Assessment |
|---|---|
| Complexity | Low — update README, PROJECT_DESIGN.md, modal_app.py app name |
| Cost | None |
| Scalability | Name scales across model tiers (95M / 350M / 1B) |
| Team familiarity | N/A |

**Pros:** Short, memorable, meaningful (small-yet-efficient + binary), works as a code/
app identifier, no trademark conflicts expected.
**Cons:** Introduces a new proper noun that must be applied consistently everywhere.

## Trade-off analysis
Naming the model (Option B) is strictly better for a project that intends to ship
inference endpoints, checkpoints, and documentation. The cost is near zero (a name is a
string constant) and the benefit is a consistent, searchable identifier. Option A leaves
the model anonymous, which becomes awkward once there are checkpoints, an endpoint URL,
and a README to maintain.

## Consequences
- What becomes easier: referring to the model in README/PROJECT_DESIGN.md, naming the
  Modal app and inference endpoint, labeling checkpoints.
- What becomes harder: none of substance.
- What to revisit: if a trademark conflict or community naming preference emerges before
  release, revisit the name at that point.

## Action items
1. [x] Add TEEKSHA to README.md header and project description
2. [x] Add TEEKSHA to PROJECT_DESIGN.md
3. [ ] Reference TEEKSHA as the Modal app name / endpoint identifier in modal_app.py
4. [ ] Record TEEKSHA in checkpoint metadata (config hash runs)
