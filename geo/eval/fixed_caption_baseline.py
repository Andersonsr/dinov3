"""
Fixed-caption baseline: a copy of a run's generated captions with every prediction replaced by one caption that
ignores the image. Evaluated like any run (eval_fossilvl.py, n-gram metrics), it shows how much of a model's label
recall the text prior alone gives.

The default caption has the most frequent composition labels of the training set (eval/labels_train.json), in the
wording of the references: Arbustos as main constituent (27% of the samples with main constituents), Esferulitos as
secondary (46%), Calcita (99%) and sizes Muito pequeno (54%) and Pequeno (69%).

The output keeps the samples, references and images of the input, in a folder named after the baseline, with the
input's file name, so it can be passed to eval_fossilvl.py next to the runs:

    python geo/eval/fixed_caption_baseline.py --input <run dir> --out_dir <checkpoints>/baseline-fixed-caption
    python geo/eval/eval_fossilvl.py --inputs <run dir> <checkpoints>/baseline-fixed-caption ...
    python geo/eval/fixed_caption_baseline.py --input <run dir> --out_dir <dir> --caption "A lâmina apresenta ..."
"""
import json
import os
import sys
from argparse import ArgumentParser

CAPTION = ('A lâmina apresenta arbustos como constituintes principais e esferulitos como constituintes secundários. '
           'Os elementos são compostos atualmente por calcita. '
           'O tamanho dos elementos varia de muito pequeno (< 0,2 cm) a pequeno (0,2-0,5 cm).')


def main():
    parser = ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input', required=True, help='run folder or generated-captions file whose samples are used')
    parser.add_argument('--out_dir', required=True, help='output folder; its name is the setting name in the evals')
    parser.add_argument('--caption', default=CAPTION, help='the fixed caption (default: most frequent labels)')
    parser.add_argument('--split', default='val', help='run folder: split of generated_captions_<split>_<campo>_<ckpt>.json')
    parser.add_argument('--campo', default='composition', help='run folder: campo of the generated-captions file')
    parser.add_argument('--ckpt', default='last', help='run folder: checkpoint of the generated-captions file')
    args = parser.parse_args()

    path = args.input.rstrip('/\\')
    if os.path.isdir(path):
        path = os.path.join(path, f'generated_captions_{args.split}_{args.campo}_{args.ckpt}.json')
    if not os.path.isfile(path):
        sys.exit(f'{path} not found (see --split, --campo, --ckpt)')
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    data['generated'] = [dict(g, prediction=args.caption) for g in data['generated']]
    data['baseline'] = {'caption': args.caption, 'samples_from': os.path.abspath(path)}
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, os.path.basename(path))
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f'{len(data["generated"])} samples with the fixed caption saved to {out}:\n{args.caption}')


if __name__ == '__main__':
    main()
