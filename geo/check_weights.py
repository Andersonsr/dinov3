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
        n, bad, largest = 0, [], 0.0
        for name, t in tensors(path):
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

    for state in sorted(glob.glob(os.path.join(folder, '**', 'trainer_state.json'), recursive=True)):
        history = json.load(open(state)).get('log_history', [])
        losses = [(h.get('step'), h['loss'], h.get('grad_norm')) for h in history if 'loss' in h]
        if not losses:
            continue
        first_bad = next(((s, l) for s, l, _ in losses if not math.isfinite(l)), None)
        print(f'\n{os.path.relpath(state, folder)}: {len(losses)} logged losses, first {losses[0][1]:.4g}, '
              f'last {losses[-1][1]}' + (f', first non-finite at step {first_bad[0]}' if first_bad else ''))
        for s, l, g in (losses if len(losses) <= 6 else losses[:3] + losses[-3:]):
            print(f'    step {s}: loss {l}, grad_norm {g}')


if __name__ == '__main__':
    main(sys.argv[1])
