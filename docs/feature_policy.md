# Feature policy

Runtime gate for one-shot analysis. The match pipeline and the MatchReport flags both read `opencourtvision.policy.resolve`. A feature that is off is not run. The report section is `{status: disabled, reason: region_default_off}`.

Set the region with an explicit value. `vamos analyze match.mp4 --region ES` or the match pipeline's `--region`. Nothing in this module looks up an IP address or sends the video anywhere.

## Table

| Request | Line calls | Inferred scoring | Ball speed | 3D outputs | Frame push to a second device | Manual score |
|---|---|---|---|---|---|---|
| `US` | off | off | off | off | off | on |
| Spain and EU member states (`ES`, `FR`, `DE`, …) | on | on | on | off | off | on |
| Any other code (`GB`, `JP`, `EU`, `ROW`, …) | off | off | off | off | off | on |
| Not a two-letter code (`None`, `""`, `USA`) | off | off | off | off | off | on |

Unknown and non-EU requests use the US set. The decision records `unknown` for a value that is not two letters, and `fallback` when the restrictive set was used for a request that was not `US`. The effective `region` stored for those cases is `US`.

3D outputs and frame push stay off in every region. A config override cannot turn them on. Manual score entry stays on in every region. A config override cannot turn it off. Only automatic inferred scoring is gated.

## Gentil

Gentil EP 3 393 608 is still to be checked before line calls ship in the EU. The default table leaves EU and Spain line calls **on**. To hold them, pass overrides into `resolve` without editing the decision code:

```python
from opencourtvision.policy import PolicyConfig, resolve

held = PolicyConfig(overrides={"ES": {"line_calls": False}, "FR": {"line_calls": False}})
resolve("ES", held).allows("line_calls")  # False; the line-call stage is not called
```

A star row (`*`) applies to every region. A region-specific row wins over the star row.

## Where it is consulted

- `opencourtvision.pipeline.run` runs line calls, ball speed, inferred scoring, 3D, and frame push through `apply_match_gates`. The user's `--final` is applied earlier, as a manual score, and is not removed when inferred scoring is off.
- `opencourtvision.api.match_report.default_feature_flags` writes the report's `region.features` from the same decision.
- `vamos analyze --region` is the command-line setting. `--policy-only` prints the decision and does not read the video.

This is not `editloop.build.flags` and not `scoring/region_config.py`. Those still decide the older storefront profile and the whole-match decoder. `--region` is passed to both; inferred scoring follows this table.
