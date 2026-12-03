"""
Scans every .safetensors / .bin file under a model folder (full weights, LoRA adapters, checkpoint-* subfolders) for
NaN/inf values, one tensor at a time (CPU, no GPU needed), and prints the training losses of any trainer_state.json.

    python geo/check_weights.py /path/to/finetuning/qwen3-4B-thinking/
"""
import glob
import json
import math
import os
import sys

import torch
from safetensors import safe_open


def tensors(path):
    if path.endswith('.safetensors'):
        with safe_open(path, framework='pt') as f:
            for name in f.keys():
                yield name, f.get_tensor(name)
    else:
        state = torch.load(path, map_location='cpu', weights_only=True)
        yield from state.get('state_dict', state).items()


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, '**', '*.safetensors'), recursive=True) +
                   glob.glob(os.path.join(folder, '**', '*.bin'), recursive=True))
    if not files:
        sys.exit(f'no .safetensors or .bin files under {folder}')
    for path in files:
        if os.path.basename(path) == 'training_args.bin':  # the pickled trainer config, not weights
            continue
        n, bad, largest = 0, [], 0.0
        try:
            loaded = list(tensors(path))
        except Exception as e:  # e.g. other pickled trainer objects: not a weights file
            print(f'--  {os.path.relpath(path, folder)}: skipped, not a weights file ({type(e).__name__})')
            continue
        for name, t in loaded:
            if not torch.is_tensor(t) or not t.is_floating_point():
                continue
            n += 1
            finite = torch.isfinite(t)
            if not finite.all():
                bad.append(name)
            if finite.any():
                largest = max(largest, t[finite].abs().max().item())
        status = 'BAD' if bad else 'ok '
        print(f'{status} {os.path.relpath(path, folder)}: {n} tensors, {len(bad)} with NaN/inf, abs max {largest:.3g}'
              + (f'\n      e.g. {bad[:3]}' if bad else ''))

    # the checkpoints' trainer_state.json files repeat the same history: report the longest one
    states = sorted(glob.glob(os.path.join(folder, '**', 'trainer_state.json'), recursive=True),
                    key=lambda s: len(json.load(open(s)).get('log_history', [])))
    for state in states[-1:]:
        history = json.load(open(state)).get('log_history', [])
        losses = [(h.get('step'), h['loss'], h.get('grad_norm')) for h in history if 'loss' in h]
        if not losses:
            continue
        # the HF Trainer filters NaN losses out of the logged loss (logging_nan_inf_filter): a broken run can log a
        # finite loss (e.g. 0.0) with a NaN grad_norm, so either one counts
        first_bad = next(((s, l) for s, l, g in losses
                          if not math.isfinite(l) or (g is not None and not math.isfinite(g))), None)
        print(f'\n{os.path.relpath(state, folder)}: {len(losses)} logged losses, first {losses[0][1]:.4g}, '
              f'last {losses[-1][1]}' + (f', first non-finite at step {first_bad[0]}' if first_bad else ''))
        if first_bad:  # the steps leading to the first NaN, where a growing grad_norm shows the blow-up
            i = next(k for k, (s, _, _) in enumerate(losses) if s == first_bad[0])
            shown = losses[:2] + losses[max(2, i - 5):i + 2]
        else:
            shown = losses if len(losses) <= 6 else losses[:3] + losses[-3:]
        for s, l, g in shown:
            print(f'    step {s}: loss {l}, grad_norm {g}')


if __name__ == '__main__':
    main(sys.argv[1])
