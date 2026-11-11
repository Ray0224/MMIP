"""MMIP Week9 Experiment B: real LoRA SFT on Qwen2.5-0.5B-Instruct.
Run with MMIP CUDA environment; results depend on your actual GPU.
Training data: data/processed/sft_train.jsonl (synthetic labels).
"""
from pathlib import Path
import json
import os
import random

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
os.environ.setdefault('HF_HOME', str(DATA / 'models' / 'hf_cache'))
MODEL = os.getenv('WEEK9_MODEL','Qwen/Qwen2.5-0.5B-Instruct')


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model, TaskType
    if not torch.cuda.is_available():
        raise RuntimeError('實驗 B 需要 CUDA GPU；請在本機 MMIP RTX 2060 環境執行。')
    print('GPU:', torch.cuda.get_device_name(0))
    random.seed(20261104)
    torch.manual_seed(20261104)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, trust_remote_code=False,
        device_map={'': 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        bias='none', target_modules=['q_proj','v_proj'],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model,lora)
    model.print_trainable_parameters()
    with open(DATA/'processed/sft_train.jsonl',encoding='utf-8') as f:
        records=[json.loads(x) for x in f if x.strip()]
    # Mask all prompt tokens: only assistant JSON contributes to causal-LM loss.
    # Training and benchmark sets were authored separately; no benchmark rows trained.
    class TokenDataset(torch.utils.data.Dataset):
        def __init__(self,items): self.items=items
        def __len__(self):return len(self.items)
        def __getitem__(self,i):return self.items[i]
    examples=[]
    for row in records:
        prompt=row['messages'][:2]
        target=row['messages'][2]['content']
        prompt_s=tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
        full_s=prompt_s+target+tokenizer.eos_token
        ids=tokenizer(full_s,add_special_tokens=False,truncation=True,max_length=220)['input_ids']
        n_prompt=len(tokenizer(prompt_s,add_special_tokens=False)['input_ids'])
        if n_prompt>=len(ids):continue
        examples.append({'input_ids':ids,'labels':[-100]*n_prompt+ids[n_prompt:]})
    print('SFT examples:',len(examples))
    if len(examples)<10:raise ValueError('有效資料少於10筆')
    def collate(batch):
        longest=max(len(x['input_ids']) for x in batch)
        ids=[];mask=[];labels=[]
        for x in batch:
            pad=longest-len(x['input_ids'])
            ids.append(x['input_ids']+[tokenizer.pad_token_id]*pad)
            mask.append([1]*len(x['input_ids'])+[0]*pad)
            labels.append(x['labels']+[-100]*pad)
        return {k:torch.tensor(v,dtype=torch.long) for k,v in [('input_ids',ids),('attention_mask',mask),('labels',labels)]}
    output=DATA/'models'/'sft_lora'
    output.mkdir(parents=True,exist_ok=True)
    args=TrainingArguments(
        output_dir=str(output),num_train_epochs=3,
        per_device_train_batch_size=1,gradient_accumulation_steps=8,
        learning_rate=2e-4,fp16=True,logging_steps=5,
        save_strategy='epoch',save_total_limit=1,
        optim='adamw_torch',report_to='none',remove_unused_columns=False,
        gradient_checkpointing=True,seed=20261104,
        dataloader_pin_memory=False,
    )
    trainer=Trainer(model=model,args=args,train_dataset=TokenDataset(examples),data_collator=collate)
    trainer.train()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    stats={'model':MODEL,'examples':len(examples),'epochs':3,'lora_r':8,
           'lora_alpha':16,'target_modules':['q_proj','v_proj'],
           'gpu':torch.cuda.get_device_name(0),'train_metrics':trainer.state.log_history}
    (DATA/'results'/'sft_training_log.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    print('已儲存 LoRA adapter：',output)

if __name__=='__main__':main()
