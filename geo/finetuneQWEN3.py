import math
import os
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


class StopOnNaN(TrainerCallback):
    """Stops training at the first logged non-finite loss, grad_norm or eval loss, and skips the checkpoint of that
    step, so the last saved checkpoints stay clean (save_total_limit would otherwise rotate them out). The logged loss
    can hide NaN (the Trainer filters NaN losses out of it, logging 0.0), but grad_norm shows it. Checks happen at
    every log, so keep logging_steps <= save_steps: a checkpoint saved between two logs could already be NaN."""

    def __init__(self):
        self.stopped_at = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        bad = {k: v for k, v in (logs or {}).items()
               if k in ('loss', 'grad_norm', 'eval_loss') and isinstance(v, float) and not math.isfinite(v)}
        if bad:
            self.stopped_at = state.global_step
            control.should_training_stop = True
            control.should_save = False  # the log comes before the save of the same step
            print(f'step {state.global_step}: non-finite {bad}, stopping training without saving this step')
        return control


if __name__ == '__main__':
    # model_name = "Qwen/Qwen3-4B-Thinking-2507"
    model_name = "Qwen/Qwen3-0.6B"
    # model_name = 'Qwen/Qwen2-1.5B-Instruct'
    # model_name = "Qwen/Qwen2-0.5B"
    # model_name = "facebook/opt-350m"
    # tokenizer = AutoTokenizer.from_pretrained(model_name)

    output_dir = f'{os.environ["CLUSTER_HOME"]}/data/checkpoint/finetuning/qwen3-0.6B-finetune'
    dataset = f'{os.environ["CLUSTER_HOME"]}/data/dataset/publico-COMPLETO.txt'

    tokenizer = AutoTokenizer.from_pretrained(model_name, )

    test_data = load_dataset('text',
                             data_files=dataset,
                             encoding='utf8',
                             cache_dir=output_dir,
                             split='train[:10%]')
    
    train_data = load_dataset('text',
                              data_files=dataset,
                              encoding='utf8',
                              cache_dir=output_dir,
                              split='train[10%:]')

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    trainArgs = SFTConfig(
        bf16=True,
        logging_steps=100,
        logging_strategy='steps',
        learning_rate=0.0001,
        output_dir=output_dir,
        save_strategy='steps',
        save_steps=100,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        warmup_steps=0.03,
        lr_scheduler_type='cosine',
        packing=True,
        resume_from_checkpoint=True,
        save_total_limit=10,
        sddp_find_unused_parameters=False,
        # fsdp="full_shard",
    )

    stop_on_nan = StopOnNaN()
    trainer = SFTTrainer(
        model_name,
        train_dataset=train_data,
        eval_dataset=test_data,
        peft_config=config,
        args=trainArgs,
        callbacks=[stop_on_nan],
    )

    trainer.train(resume_from_checkpoint=False)
    if stop_on_nan.stopped_at is None:
        trainer.save_model(output_dir)
    else:
        print(f'training diverged at step {stop_on_nan.stopped_at}: the final model was not saved; '
              f'the last checkpoint-* in {output_dir} is the last clean one')