# ADR-002: Colab Torch Installation Strategy

## Status
Accepted

## Date
2026-12-08

## Context
FORGE training runs on Google Colab for GPU access. Colab provides a preinstalled
torch+CUDA stack that is tested against the runtime's NVIDIA driver. The project uses
`uv.lock` to pin all dependencies for reproducibility.

Installing torch from the lockfile on Colab causes two problems:
1. **Slow**: downloading and reinstalling torch+CUDA takes 5-10 minutes per session.
2. **Driver mismatch risk**: the lockfile may pin a CUDA version incompatible with
   Colab's current driver, causing silent correctness issues or crashes.

## Decision
The Colab runner notebook (`notebooks/colab_runner.ipynb`) installs all dependencies
*except* torch, torchvision, torchaudio, and nvidia-* packages. It keeps whatever
torch+CUDA Colab provides.

The install flow:
1. `uv export --extra gpu --no-hashes --no-emit-project > /tmp/req.txt`
2. Strip lines matching `^(torch|torchvision|torchaudio|nvidia-|triton)` from req.txt
3. `uv pip install --system -r /tmp/req_filtered.txt`
4. `uv pip install --system --no-deps -e .`
5. Assert `torch.cuda.is_available()` or fail with a clear error message

Run metadata records `torch_source: colab_preinstalled` alongside the actual torch
version, CUDA version, and GPU name so results are fully traceable even though torch
didn't come from the lockfile.

Python 3.13 (Colab's current default) is added to the CI matrix alongside 3.12 to
catch compatibility issues before they reach Colab.

## Consequences
- Colab sessions start in under 2 minutes instead of 10+.
- Torch version on Colab may differ from the lockfile. This is acceptable because:
  - Run metadata records the exact versions used.
  - Training results are always tied to their metadata, never assumed to match local runs.
  - The lockfile remains authoritative for local/CI reproducibility.
- If Colab updates torch and it breaks a dependency, the CI matrix (which does install
  from the lockfile) will catch it on the 3.13 job.
- The `gpu` optional-dependency group exists as a hook for future GPU-only deps (e.g.,
  flash-attn, bitsandbytes) that should only install on Colab/GPU machines.
