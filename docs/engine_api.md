# Engine API (`opencourtvision.api`)

One stable call shape for every Vamos client (web beta, Mac job runner, iPhone, Watch). Clients code against this, and
engines swap behind it one piece at a time (scoreboard gate).

```python
from opencourtvision import api
m  = api.analyze("match.mp4", {"engine": "real", "work": "/tmp/w", "final": "6-4 6-3"})   # MatchResult
m2 = api.reinfer(m, [{"item_id": "pw-3", "value": "B"}])                                  # one-tap fixes
r  = api.render(m2, "vamos_clean_v1", {"score_overlay": False, "long_shot_mode": "receiver", "out": "reel.mp4"})
```

## MatchResult (`vamos.match_result.v1`, JSON via `to_dict()` / `from_dict()`)

| field | contents | source today |
|---|---|---|
| `points` | session points (`id, A, B, first_hit, last_hit, hits, react, favorite, winner, winner_src, winner_confidence, bounce, player_id, ...`) | real: `app.analyze` pipeline; stub: synthetic fixture |
| `score_timeline` | per point `{point, t, winner, before, after, verified, note}`; `before/after` = sets, games, pts, server, tiebreak, call | real: `scoring.rules` exact replay |
| `uncertain_queue` | fix-screen items `{id, kind, point, t, confidence, prompt, options, current}` | real: `app.review.build_queue` |
| `clips` | whole-point clips `{point, a, b, score, favorite}` | real: `style.plan.whole_bounds` |
| `reel_plan` | `vamos.reel_plan.v1` or `null` (reason in `meta.notes`) | real: `style.plan.plan_reel` |
| `players` | `{id: A/B, team, side, identity: court_side_role}`; never faces/biometrics | **stub** until the 4-player ID tracker |
| `meta` | `engine` (real/stub), `stubbed` (list), `fallback_reason`, sport, teams, final, video, work, `fixed`, `n_corrections` | |

## Calls

- `analyze(video, opts)`: `opts.engine` = `real` (default) | `stub` | `auto` (real if the file exists and ffmpeg is present, else stub with `meta.fallback_reason`). Other opts: `work, final, mode (match|rallies), sport, teams, format_preset, first_server`; stub: `n_points, seed`.
- `reinfer(match, corrections)`: pure (never mutates the input), all-or-nothing. A correction is `{value, item_id}` or `{value, kind, point}`, plus optional `source` (`user|confirm|watch`). Kinds: `point_winner` (A/B/skip), `bounce` ({x,y} court-normalised, or "none"), `player_id` ({near/far: A/B}), `cut_off` (bool), `score_check` (ok/wrong). Fields that look like faces, biometrics, names or media are rejected. Recomputes score timeline, queue, clips and reel plan. Persisting fixes and the opt-in collector upload are the caller's job.
- `render(match, preset, opts)`: `score_overlay` (default true; false drops the score bug and the score captions), `long_shot_mode` (`hitter|receiver|auto`; recorded in the plan, camera not wired yet), `aspect, max_points, out, dry_run`. Stub matches and `dry_run` return the plan only (`rendered: false`).

No new dependencies. Imports only modules that ship in both the US and full builds (`scoring.rules`, not the whole-match decoder).
