"""
Finds where a FossilVL training step first becomes non-finite: builds the model as trainFossilVL.py does (same --conf,
--config, --set and vlm-tuning encoder settings), takes one training batch and checks, on one GPU, the encoder output,
the projection output, the decoder input, the targets of the loss, the decoder logits (with the image and on the text
alone), the loss and the gradients (stage 1: projection trained, encoder and decoder frozen).

    python geo/debug_nan.py --conf geo/config/basecluster.yaml --campo composition \
        --set decoder.name=/path/to/qwen3-4B-thinking/ data.train=/path/to/conv_train.json
"""
import argparse
import os
import sys

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ConversationDataset, conversation_collate, data_options  # noqa: E402
from model.fossilVL import FossilVL  # noqa: E402
from trainFossilVL import vlm_tuning_encoder_conf  # noqa: E402


def report(name, x):
    x = x.detach().float()
    finite = torch.isfinite(x)
    ok = bool(finite.all())
    vals = x[finite]
    stats = f'abs max {vals.abs().max():.3g}, mean {vals.mean():.3g}' if vals.numel() else 'no finite values'
    print(f'{"ok " if ok else "BAD"} {name:34s} shape {tuple(x.shape)}, {int((~finite).sum())} non-finite, {stats}')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--conf', default='geo/config/base.yaml')
    p.add_argument('--config', default=None, help='encoder config (as trainFossilVL.py --config)')
    p.add_argument('--campo', default=None)
    p.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE')
    p.add_argument('--batch_size', default=4, type=int)
    args = p.parse_args()

    conf = OmegaConf.load(args.conf)
    if args.config:
        conf.encoder.config_path = args.config
    for override in args.set:
        conf.merge_with_dotlist([override])
    vlm_tuning_encoder_conf(conf)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    sizes = list(conf.encoder.size)
    dataset = ConversationDataset(conf.data.root, conf.data.train, groups=conf.data.get('groups'),
                                  campos=[args.campo] if args.campo else None, min_size=max(sizes),
                                  **data_options(conf))
    batch = conversation_collate([dataset[i] for i in range(args.batch_size)])

    model = FossilVL(conf)
    if conf.decoder.apply_lora and not hasattr(model.decoder.model, 'peft_config'):
        model.decoder.apply_lora(conf)
    model.to(device)
    model.requires_grad_(False)
    model.projection.requires_grad_(True)  # stage 1
    if model.scale_embedding is not None:
        model.scale_embedding.requires_grad_(True)
    print(f'decoder {conf.decoder.name}, dtype {next(model.decoder.parameters()).dtype}, '
          f'peft adapter: {hasattr(model.decoder.model, "peft_config")}')

    bad = [n for n, t in model.decoder.state_dict().items() if t.is_floating_point() and not torch.isfinite(t).all()]
    print(f'{"BAD" if bad else "ok "} decoder weights: {len(bad)} tensors with NaN/inf {bad[:3]}')
    bad = [n for n, t in model.encoder.state_dict().items() if t.is_floating_point() and not torch.isfinite(t).all()]
    print(f'{"BAD" if bad else "ok "} encoder weights: {len(bad)} tensors with NaN/inf {bad[:3]}')

    size = model.input_size(batch['size']) if len(model.encoder_sizes()) > 1 else None
    images = model.image_tensors(batch['image'], size).to(device)
    report('images', images)
    features = model.encoder(images, return_grid=model.use_grid)
    report('encoder output', features)
    tokens = model.project(features, batch.get('size'), batch.get('scale'), size)
    report('projection output (visual tokens)', tokens)

    ids = model.decoder.prepare_inputs(batch['conversation']).to(device)
    inputs = model.decoder.merge_inputs(tokens, model.decoder.get_input_embeds(ids), ids)
    report('decoder input embeddings', inputs['input_embeddings'])
    labels = inputs['labels']
    targets = (labels != -100).sum(1).tolist()
    print(f'{"BAD" if not all(targets) else "ok "} target tokens per row: {targets} (labels dtype {labels.dtype})')
    row = labels[0][labels[0] != -100]
    print(f'    row 0 target: {model.decoder.tokenizer.decode(row.long())[:150]!r}')

    with torch.no_grad():
        text_logits = model.decoder.model(input_ids=ids).logits
    report('decoder logits, text only', text_logits)

    out = model.decoder({k: v.to(device) for k, v in inputs.items()})
    report('decoder logits, with image', out.logits)
    report('loss', out.loss)
    out.loss.backward()
    grads = {n: q.grad for n, q in model.named_parameters() if q.requires_grad and q.grad is not None}
    bad = [n for n, g in grads.items() if not torch.isfinite(g).all()]
    print(f'{"BAD" if bad else "ok "} gradients: {len(bad)}/{len(grads)} trained tensors non-finite {bad[:3]}')


if __name__ == '__main__':
    main()
