# AGENTS.md

## Cursor Cloud specific instructions

SLIMAI is a config-driven PyTorch + MMEngine deep-learning framework for digital
pathology (classification / detection / DINO / MIL). It is a Python CLI toolkit,
not a web service — there are no servers, databases, or ports to run. You
exercise it by launching training/inference/evaluation jobs.

### Environment

- Dependencies live in a Python venv at `/workspace/.venv` (gitignored). The
  startup update script creates it and installs a **CPU** build of PyTorch plus
  the framework deps. Always invoke tools with `.venv/bin/python`.
- This VM is CPU-only. The full `chore/requirements.txt` targets GPU machines
  (`tensorrt`, `onnxruntime-gpu`, `xformers`, `deepspeed`); those are
  intentionally NOT installed here. The CPU dependency set is inlined in the
  startup update script.
- `torch` is pinned to `2.9.x`. Do not "upgrade" to 2.10+: `slimai.check_env()`
  (called inside `Runner.__init__`) compares versions as **strings**, so e.g.
  `"2.12.1" < "2.7.0"` lexically and the check wrongly fails. `2.9.x` satisfies
  both the real `>=2.7.0` requirement and the buggy lexical comparison.

### The `sdk` (WSI reader) dependency

- Several modules unconditionally `from sdk.reader import ...`
  (`slimai/data/loader/*tile_loader.py`, `slimai/helper/features/{pipeline,compose}.py`).
  `sdk` is the proprietary KFBIO whole-slide-image reader, supplied to production
  Docker images via `COPY --from=sdk` and is not in this repo or on PyPI.
- The update script writes a tiny **stub** `sdk` package into the venv's
  `site-packages` so imports succeed. The stub raises a clear `RuntimeError` if a
  reader is actually invoked. This unblocks all non-WSI paths (MNIST
  classification, ONNX export, unit tests). WSI-based pipelines (`wsi_mil`,
  feature extraction, tile loaders) cannot read real slides here.
- The stub is intentionally installed only inside the venv (never committed to
  the repo root) so it never shadows the real `sdk` for production users.

### Running things

- `slimai` must be on `PYTHONPATH` (the package lives at the repo root). The
  entry script adds its own dir, not the repo root, so run with
  `PYTHONPATH=/workspace`.
- `run.py` defaults to `--device cuda`; pass `--device cpu` on this VM.
- Hello-world / smoke training (MNIST classification, auto-downloads data to
  `/.slimai/cache/dataset/mnist`):
  ```bash
  PYTHONPATH=/workspace .venv/bin/python tools/run.py \
    --config slimai/templates/classify.py --device cpu --work_dir /tmp/exp
  ```
  The committed `classify.py` runs 32 epochs over full MNIST; for a quick CPU
  smoke check, point `--config` at a copy with `max_epoch`/`max_sample_num`
  reduced and `RUNNER.gradient.amp=False` (do not edit the committed template).
- `/.slimai/cache` is a hardcoded cache root (`slimai/helper/utils/cache.py`,
  `CACHE_ROOT_DIR`) at the filesystem root; it must exist and be writable. The
  update script creates it (best-effort, may need sudo on a fresh VM).
- SwanLab experiment logging is optional and is skipped automatically when no
  login/TTY is available — the warning "Error in initializing swanlab" is benign.

### Tests / lint

- Tests: `.venv/bin/python -m pytest tests/` (no `PYTHONPATH` needed; cwd is the
  repo root). As of setup, 15/24 pass. The 9 failures are pre-existing and
  unrelated to the environment: they depend on author-machine-specific hardcoded
  paths (e.g. `/hzztai/wangqiang/.../label_catalog.yaml`) or are test/code mock
  mismatches (e.g. `_FakeInnerViT` lacking `.heads`, `None.copy()`,
  `MLP` layer-norm shape). Do not "fix" these as part of environment work.
- No formal linter is configured (the repo uses `yapf` formatting only). Use
  `.venv/bin/python -m compileall slimai tools` as a quick static check.
