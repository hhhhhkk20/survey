import torch
import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence
import os
from transformers import Trainer, TrainerCallback
from Dataset import EHRGeneratorDataset


IGNORE_INDEX = -100
SEP = '<SEP>'

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="")


@dataclass
class DataArguments:
    train_root_path: str = field(default='', metadata={"help": "Path to the training data."})
    eval_root_path: str = field(default='', metadata={"help": "Path to the training data."})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    output_dir: str = field(default="")
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length. Sequences will be left padded (and possibly truncated)."},
    )
    


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, attention_mask = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels",'attention_mask'))

        def left_pad_sequences(sequences: Sequence[torch.Tensor], padding_value: int) -> torch.Tensor:
            max_length = max(sequence.size(0) for sequence in sequences)
            padded_sequences = []
            for sequence in sequences:
                pad_length = max_length - sequence.size(0)
                if pad_length > 0:
                    padding = sequence.new_full((pad_length,), padding_value)
                    sequence = torch.cat((padding, sequence), dim=0)
                padded_sequences.append(sequence)
            return torch.stack(padded_sequences, dim=0)

        # Left-pad so Qwen2 Flash Attention sees real tokens in the final column.
        input_ids = left_pad_sequences(input_ids, self.tokenizer.eos_token_id)
        labels = left_pad_sequences(labels, IGNORE_INDEX)
        attention_mask = left_pad_sequences(attention_mask, 0)
        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )


class CheckpointAtStepsCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 1000 == 999:
            control.should_save = True
        return control


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = EHRGeneratorDataset(tokenizer=tokenizer, data_path=data_args.train_root_path, ref_range_json_path="reference_range.json", use_ref_range_posibility=0) # for this version, we haven't use ref range.
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    if data_args.eval_root_path:
        eval_dataset = EHRGeneratorDataset(tokenizer=tokenizer, data_path=data_args.eval_root_path,  ref_range_json_path="reference_range.json", use_ref_range_posibility=1)
        return dict(train_dataset=train_dataset, eval_dataset = eval_dataset, data_collator=data_collator)
    return dict(train_dataset=train_dataset, data_collator=data_collator)


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    training_args.output_dir = os.path.join(training_args.output_dir)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2',
    )
    model.config.use_cache = False

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        trust_remote_code=True,
    )
    
    # 添加special tokens
    special_tokens = [SEP]
    new_tokens = []
    for token in special_tokens:
        if token not in tokenizer.get_vocab():
            new_tokens.append(token)
    
    if new_tokens:
        tokenizer.add_tokens(new_tokens)
        model.resize_token_embeddings(len(tokenizer))
        print(f"Added {len(new_tokens)} new special tokens: {new_tokens}")
        print(f"Model embedding size resized to: {len(tokenizer)}")

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    trainer = Trainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    trainer.add_callback(CheckpointAtStepsCallback())
    tokenizer.padding_side = "left"
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
