from torch.optim import AdamW
from dataset import ConversationDataset, DatasetBatchSampler, conversation_collate, DistributedDatasetBatchSampler, data_options
from model.fossilVL import FossilVL, save_checkpoint
from omegaconf import OmegaConf
import argparse
import torch
import os
import json
from tqdm import tqdm
import wandb
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.checkpoint.state_dict import StateDictOptions



def train_epoch(model, optim, loader, epoch, max_grad_norm=None, run=None):
    bar = not torch.accelerator.is_available() or torch.cuda.current_device() == 0
    if bar:
        pbar = tqdm(total=len(loader), desc=f"training progress epoch: {epoch}")

    # the parameters trained in this stage (requires_grad changes between the stages, not within an epoch)
    trainable = [p for group in optim.param_groups for p in group['params'] if p.requires_grad]
    epoch_loss = []
    skipped = 0
    for i, batch in enumerate(loader):
        # print(batch.keys())
        optim.zero_grad()
        output = model(batch)
        output.loss.backward()
        # NaN guard: the gradient norm over all ranks (FSDP reduces it across them, so every rank takes the same
        # decision); a step with a non-finite norm (NaN/inf loss or gradients) is skipped, as one would otherwise
        # spread NaN to every weight through AdamW. Gradients are also clipped to max_grad_norm when it is set
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm or float('inf'))
        norm = norm.full_tensor() if hasattr(norm, 'full_tensor') else norm
        if not torch.isfinite(norm):
            optim.zero_grad()
            skipped += 1
        else:
            optim.step()
            epoch_loss.append(output.loss.detach().cpu().item())
        if run is not None:  # rank 0's loss; the norm and the skip decision are the same on every rank
            run.log({'train/step': epoch * len(loader) + i, 'train/loss': output.loss.detach().cpu().item(),
                     'train/grad_norm': norm.item(), 'train/skipped_steps': skipped,
                     **{f'train/lr_group{k}': g['lr'] for k, g in enumerate(optim.param_groups)}})
        # print('loss', output.loss)
        if bar:
            pbar.update(1)
            if skipped:
                pbar.set_postfix(skipped_steps=skipped)

    if skipped:
        print(f'epoch {epoch}: skipped {skipped}/{len(loader)} steps with non-finite gradients')
    return sum(epoch_loss)/len(epoch_loss) if epoch_loss else float('nan')


def val_epoch(model, loader):
    epoch_loss = []
    bar = not torch.accelerator.is_available() or torch.cuda.current_device() == 0
    if bar:
        pbar = tqdm(total=len(loader), desc=f"validation progress")
    
    for batch in loader:
        with torch.no_grad():
            output = model(batch)
            epoch_loss.append(output.loss.detach().cpu().item())
            # print('loss', output.loss)
    
        if bar:
            pbar.update(1)
    
    return sum(epoch_loss)/len(epoch_loss)


def vlm_tuning_encoder_conf(conf):
    # encoder.config_path a vlm-tuning run's config.yaml (it has model.name, an SSL config has MODEL): the encoder
    # settings come from the run, overwriting the ones in --conf / --average_local
    run = OmegaConf.load(conf.encoder.config_path)
    run_name = run.get('model', {}).get('name')
    if not run_name:
        return

    family = run_name.split(':')[0]
    if family not in ('DINOtxt', 'DualEncoder', 'CLIP'):
        raise ValueError(f'{conf.encoder.config_path}: vlm-tuning {family} runs are not supported (DINOtxt, DualEncoder, CLIP)')

    # vlm-tuning trains on geo at dataset.resolutions (two: both magnifications, as encoder.size here), else
    # model.image_size; runs saved with the removed dataset.multiresolution false used the largest resolution only
    if run.get('dataset', {}).get('name') == 'geo' and run.dataset.get('resolutions'):
        size = list(run.dataset.resolutions)
        if run.dataset.get('multiresolution') is False:
            size = size[-1:]
    else:
        size = [run.model.get('image_size', 224)]

    run_values = {'name': family, 'size': size, 'average_patch': bool(run.model.get('average_local', False))}
    current = OmegaConf.to_container(conf.encoder, resolve=True)
    for key, value in run_values.items():
        old = current.get(key)
        if old is not None and old != value:
            print(f'WARNING: encoder.{key} overwritten by the vlm-tuning run {conf.encoder.config_path}: {old} -> {value}')
        conf.encoder[key] = value


def train_encoder_head(model):
    # DualEncoder with encoder.train_head: its vision head (e.g. the Q-Former aligned in vlm-tuning) is trained with the
    # projection in both stages, while the backbone stays frozen (stage 2: unless train.stage2.frozen_encoder is false)
    if getattr(model.encoder, 'train_head', False):
        model.encoder.head.requires_grad_(True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--conf', '-c', type=str, default='geo/config/base.yaml')
    parser.add_argument('--save_path', '-s', type=str, default=None)
    parser.add_argument('--encoder_config', '-w', type=str, default=None)
    parser.add_argument('--campos', '--campo', '-f', nargs='+', default=None,
                        help='description types to train on, e.g. composition porosity (default: all)')
    parser.add_argument('--average_local', default=False, action='store_true', help='average local patch embeddings')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE',
                        help='override config values by dotted key, applied after the options above, e.g. '
                             'train.batch_size=8 train.stage2.epochs=5 "encoder.size=[256,512]"')

    args = parser.parse_args()
    conf = OmegaConf.load(args.conf)
    
    if args.save_path is not None:
        conf.save_path = args.save_path

    if args.encoder_config is not None:
        conf.encoder.config_path = args.encoder_config

    conf.encoder.average_patch = args.average_local
    for override in args.set:
        key = override.split('=', 1)[0]
        old = OmegaConf.select(conf, key, default='<new key>')
        conf.merge_with_dotlist([override])
        print(f'{key}: {old} -> {OmegaConf.select(conf, key)}')
    vlm_tuning_encoder_conf(conf)
    conf.data.campos = args.campos  # recorded in the saved config.yaml

    os.makedirs(conf.save_path, exist_ok=True)
    print('save path: ', conf.save_path)
    OmegaConf.save(config=conf, f=os.path.join(conf.save_path, 'config.yaml'))
        
    # print(conf)
    rank = None
    if "LOCAL_RANK" in os.environ.keys():
        # using torchrun multigpu
        rank = int(os.environ["LOCAL_RANK"])
        if torch.accelerator.is_available():
            device_type = str(torch.accelerator.current_accelerator())
            device = torch.device(f"{device_type}:{rank}")
            torch.accelerator.set_device_index(rank)
            print(f"Running on rank {rank} on device {device}")

        else:
            device = torch.device("cpu")
            device_type = str(torch.accelerator.current_accelerator())
            print(f"Running on device {device}")

        backend = torch.distributed.get_default_backend_for_device(device)
        torch.distributed.init_process_group(backend=backend, device_id=device)

    if len(conf.encoder.size) == 1:
        train_dataset = ConversationDataset(
            conf.data.root, 
            conf.data.train, 
            groups=conf.data.groups if hasattr(conf.data, 'groups') else None,
            campos=args.campos,
            **data_options(conf),
            )

        val_dataset = ConversationDataset(
            conf.data.root, 
            conf.data.val,
            groups=conf.data.groups if hasattr(conf.data, 'groups') else None,
            campos=args.campos,
            **data_options(conf),
            )

        train_loader = train_dataset.get_loader(conversation_collate, conf.train.batch_size, True)
        val_loader = val_dataset.get_loader(conversation_collate, conf.train.batch_size, True)

    elif len(conf.encoder.size) == 2:
        # Multi resolution training and validation
        train_dataset1 = ConversationDataset(
            conf.data.root, 
            conf.data.train,
            groups=conf.data.groups,
            campos=args.campos,
            **data_options(conf),
            min_size=max(conf.encoder.size),
            )

        train_dataset2 = ConversationDataset(
            conf.data.root, 
            conf.data.train, 
            groups=conf.data.groups,
            campos=args.campos,
            **data_options(conf),
            min_size=min(conf.encoder.size),
            max_size=max(conf.encoder.size),
            )
        
        train_dataset = ConcatDataset([train_dataset1, train_dataset2])

        print(f'Len datasets: {len(train_dataset1)}, {len(train_dataset2)}, {len(train_dataset)}')
        val_dataset1 = ConversationDataset(
            conf.data.root, 
            conf.data.val,
            groups=conf.data.groups,
            campos=args.campos,
            **data_options(conf),
            min_size=min(conf.encoder.size),
            max_size=max(conf.encoder.size),
            )
        
        val_dataset2 = ConversationDataset(
            conf.data.root, 
            conf.data.val,
            groups=conf.data.groups,
            min_size=max(conf.encoder.size),
            campos=args.campos,
            **data_options(conf),
            )
        
        val_dataset = ConcatDataset([val_dataset1, val_dataset2])

        train_loader = DataLoader(
            train_dataset,
            batch_sampler=DistributedDatasetBatchSampler(
                len1=len(train_dataset1),
                len2=len(train_dataset2),
                batch_size=conf.train.batch_size,
            ),
            collate_fn=conversation_collate,
        )
    
        val_loader = DataLoader(
            val_dataset,
            batch_sampler=DistributedDatasetBatchSampler(
                len1=len(val_dataset1),
                len2=len(val_dataset2),
                batch_size=conf.train.batch_size,
            ),
            collate_fn=conversation_collate,
        )
                
    model = FossilVL(conf)
    if rank == 0 or rank is None:
        print(model)
    
    # model.to(torch.bfloat16)

    if conf.decoder.apply_lora and not hasattr(model.decoder.model, "peft_config"):
        # before FSDP and the optimizer, so the adapters are sharded and optimized with the rest; lora_B starts at
        # zero, so the output does not change until stage 2 trains them (stage 1 keeps the decoder frozen).
        # A decoder loaded with an adapter (e.g. from continued pre-training) keeps that one and trains it instead
        model.decoder.apply_lora(conf)

    if "LOCAL_RANK" in os.environ.keys():
        # using torchrun multi gpu
        fsdp_kwargs = {
                "mp_policy": MixedPrecisionPolicy(
                    param_dtype=torch.float32,
                    reduce_dtype=torch.float32,
                )
            }
        model.fsdp(fsdp_kwargs)
    
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        device_type = str(torch.accelerator.current_accelerator())
        model.decoder = model.decoder.to(device)
        model.encoder = model.encoder.to(device)
        model = model.to(device)

    # the projection (and the scale embedding, the rest of the visual bridge) learns at lr * projection_lr_multiplier,
    # the other parameters at lr; lr_multiplier stays in the groups so stage 2 keeps the ratio
    bridge = [model.projection] + ([model.scale_embedding] if model.scale_embedding is not None else [])
    bridge_ids = {id(p) for module in bridge for p in module.parameters()}
    multiplier = conf.train.get('projection_lr_multiplier', 1.0)
    max_grad_norm = conf.train.get('max_grad_norm', 1.0)
    groups = [{'params': [p for p in model.parameters() if id(p) not in bridge_ids], 'lr_multiplier': 1.0},
              {'params': [p for p in model.parameters() if id(p) in bridge_ids], 'lr_multiplier': multiplier}]
    optim = AdamW([dict(g, lr=conf.train.stage1.learning_rate * g['lr_multiplier']) for g in groups])
    print(f'projection lr multiplier {multiplier}, gradient clipping at {max_grad_norm}')
    log = {'training loss': [], 'validation loss': []}

    # wandb (login and project come from the cluster's environment, e.g. WANDB_PROJECT; WANDB_MODE=disabled turns it
    # off): only global rank 0 logs, the run is named after the save folder
    run = None
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        run = wandb.init(name=os.path.basename(os.path.normpath(conf.save_path)), dir=conf.save_path,
                         config=OmegaConf.to_container(conf, resolve=True))
        run.define_metric('train/step')
        run.define_metric('train/*', step_metric='train/step')
        run.define_metric('epoch')
        run.define_metric('epoch/*', step_metric='epoch')

    def log_epoch(stage, train_loss, val_loss):
        if run is not None:
            run.log({'epoch': epoch, 'epoch/stage': stage, 'epoch/train_loss': train_loss, 'epoch/val_loss': val_loss})

    # STAGE 1
    for name, param in model.decoder.named_parameters():
        param.requires_grad = False

    for name, param in model.encoder.named_parameters():
        param.requires_grad = False
    train_encoder_head(model)
    
    epoch = 0
    print('STAGE 1')
    model.trainable_params()

    for i in range(conf.train.stage1.epochs):
        if len(conf.encoder.size) > 1:
            train_loader.batch_sampler.set_epoch(epoch)
            val_loader.batch_sampler.set_epoch(epoch)

        train_loss = train_epoch(model, optim, train_loader, epoch, max_grad_norm, run)
        val_loss = val_epoch(model, val_loader)
        log['training loss'].append(train_loss)
        log['validation loss'].append(val_loss)
        log_epoch(1, train_loss, val_loss)
        epoch += 1

    # STAGE 2 PREP
    # TODO: add lora option to encoder
    for name, param in model.decoder.named_parameters():
        param.requires_grad = not conf.decoder.apply_lora

    for name, param in model.encoder.named_parameters():
        param.requires_grad = not conf.train.stage2.frozen_encoder
    train_encoder_head(model)


    # LoRA was applied before FSDP; only the adapters of the decoder are trained
    if hasattr(model.decoder.model, "peft_config"):
        for name, param in model.decoder.named_parameters():
            param.requires_grad = False

        model.decoder.model.set_adapter("default")
        model.decoder.model.enable_adapters()

    for group in optim.param_groups:
        group['lr'] = conf.train.stage2.learning_rate * group['lr_multiplier']

    print('STAGE 2')
    model.trainable_params()
    
    # STAGE 2
    for i in range(conf.train.stage2.epochs):
        if len(conf.encoder.size) > 1:
            train_loader.batch_sampler.set_epoch(epoch)
            val_loader.batch_sampler.set_epoch(epoch)

        train_loss = train_epoch(model, optim, train_loader, epoch, max_grad_norm, run)
        val_loss = val_epoch(model, val_loader)
        log_epoch(2, train_loss, val_loss)
        epoch += 1
        
        log['training loss'].append(train_loss)
        log['validation loss'].append(val_loss)

        # Log and chekpointing
        with open(os.path.join(conf.save_path, 'log.json'), 'w') as f:
            json.dump(log, f, indent=2) 

        if "LOCAL_RANK" in os.environ.keys():
            model_state_dict = get_model_state_dict(
                model=model,
                options=StateDictOptions(
                    full_state_dict=True,
                    cpu_offload=True,
                )
            )
        
        else:
            model_state_dict = model.state_dict()

        # with FSDP only rank 0 gets the full state dict (the other ranks get an empty one), so only rank 0 saves;
        # the checkpoints keep only the trained weights (see save_checkpoint), e.g. the LoRA adapters, not the decoder
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            if val_loss <= min(log['validation loss']):
                save_checkpoint(model, os.path.join(conf.save_path, f'best_checkpoint.pt'), model_state_dict)

            save_checkpoint(model, os.path.join(conf.save_path, f'last_checkpoint.pt'), model_state_dict)

    if run is not None:
        run.finish()

    if torch.distributed.is_initialized():
        # NCCL collectives are asynchronous: without this, the other ranks reach the end of the script and exit with
        # their last get_model_state_dict gathers still in flight, and rank 0 waits for them until the NCCL timeout
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
        