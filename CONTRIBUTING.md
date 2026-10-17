# OpenCourtVision development guide (internal)

OpenCourtVision is a private, proprietary project. This guide covers setup, style, tests, the eval, and the PR process for people with repo access.

## Dev setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[reel,dev]"      # on Apple Silicon also: pip install -e ".[stt]"
ffmpeg -version                    # needs ffmpeg/ffprobe (static build in ~/bin recommended; see README)
```

## Code style

- Python 3.10+, `ruff check .` must pass (config in `pyproject.toml`).
- Keep stages small and functional. Each stage takes plain data (lists of dicts, numpy arrays) and returns plain data. CLIs stay thin and the logic lives in the package.
- No hardcoded personal paths, names, or match data. Use CLI args, env vars (`OCV_*`) or config files.
- Never commit footage, audio, model weights, or pipeline outputs (see `.gitignore`). Tests and benchmarks use synthetic clips only.
- If you change behaviour, update the README and the benchmark numbers in it.

## Tests and the eval

```bash
python -m pytest -q                         # unit + end-to-end tests on synthetic clips (~15 s)
python benchmarks/make_samples.py           # (re)generate benchmarks/data/ and ground truth
python benchmarks/run_eval.py --json out.json
```

Detection changes should include before/after `run_eval.py` output in the PR. To add a benchmark scenario, add it
to `opencourtvision/synthetic.py` (`scenario()` and `SCENARIOS`) and commit its ground-truth JSON.

## PR process

1. Open or pick an issue (seeded ideas live in `.github/ISSUE_SEED/`). For bigger changes, discuss the approach first.
2. Branch from `main`, keep PRs focused, and write clear commit messages.
3. Make sure `ruff check .` and `pytest` pass, and include the eval output if detection changed.
4. Fill in the PR template. A maintainer reviews it, and we squash-merge.

## Contact

Questions: antonyvo@mail.grokbot.com.
