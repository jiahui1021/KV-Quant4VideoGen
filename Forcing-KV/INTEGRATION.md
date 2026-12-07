# Forcing-KV integration

This directory is a source snapshot of the Forcing-KV inference code integrated
into this repository without its Git history.

Run the 717-frame (180 latent frames) Self-Forcing and Causal-Forcing entry point
from the repository root after downloading weights (`bash scripts/download_checkpoints.sh`):

```bash
bash Forcing-KV/scripts/run_sf_cf_717.sh --only both
```

Override defaults via environment variables if your weights live elsewhere:

```bash
FORCING_KV_PRETRAINED_ROOT=wan_models \
SF_CHECKPOINT_PATH=checkpoints/self_forcing_dmd.pt \
CF_CHECKPOINT_PATH=checkpoints/causal_forcing/chunkwise/causal_forcing.pt \
  bash Forcing-KV/scripts/run_sf_cf_717.sh --only both --prompt-index 0
```

Each workload writes its report under
`<output_root>/{self_forcing,causal_forcing}/efficiency/compression_ratio_<prompt_index>.json`.

The reported ratio compares the requested 717-frame KV-cache capacity with the
actual live grouped-cache tensors:

```text
full requested KV cache as BF16 with all heads / actual resident KV tensor bytes
```

The denominator is obtained by walking the live K/V tensors, including the
head-group and dynamic-history buffers. The numerator represents the same
180-latent-frame cache capacity with all 12 heads stored as BF16.
