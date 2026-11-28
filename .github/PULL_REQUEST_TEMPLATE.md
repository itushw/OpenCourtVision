## What & why

Closes #

## How it was tested
- [ ] `ruff check .`
- [ ] `make dev` (synthetic MatchReport v2 fixtures only)
- [ ] `python -m pytest -q` (if you touched code outside that set)
- [ ] `python benchmarks/run_eval.py` (paste before/after if detection changed; synthetic clips only)

```
<eval output>
```

## Developer Certificate of Origin

- [ ] Every commit has a `Signed-off-by` trailer (`git commit -s`). I agree to the DCO in CONTRIBUTING.md.

## Checklist
- [ ] No footage, frames, labels from a real match, weights, teacher outputs, or secrets
- [ ] No AGPL, GPL, or non-commercial dependency
- [ ] Line calls, automatic scoring, and ball speed are not switched off by country or region
- [ ] README / CONTRIBUTING updated if behaviour or CLI changed
- [ ] CLI changes keep existing flags working (or are called out above)
