"""RoadCare D-v2: stratified validation, FP32 safe LoRA training, early stopping.

This is a LOCAL System-One-style classifier, not the official TypeSafe Jev.
Uses the same input format as d_system_one.py and saves to a separate v2 path.
"""
import csv
import json
import math
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from d_system_one import ROOT, MODEL_ID, ROUTES, format_input, load_training_data

OUTPUT_V2 = ROOT / 'data' / 'models' / 'system_one_local_v2'
RESULTS_V2 = ROOT / 'data' / 'results'


def split_stratified(items, val_fraction=0.2, seed=20261112):
    if not (0 < val_fraction < 0.5):
        raise ValueError('val_fraction 必須介於 0 與 0.5 之間')
    rng = random.Random(seed)
    groups = {i: [] for i in range(len(ROUTES))}
    for item in items:
        groups[item[1]].append(item)
    train_items, val_items = [], []
    for label, group in groups.items():
        if len(group) < 3:
            raise ValueError(f'{ROUTES[label]} 類別不足以分割驗證集')
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction))
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def train_v2(epochs=12, lr=2e-5, batch=1, accum=8, max_len=128,
             val_fraction=0.2, patience=3, seed=20261112):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, TaskType, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU')
    if min(epochs, batch, accum, max_len, patience) < 1:
        raise ValueError('訓練參數必須大於零')
    torch.manual_seed(seed)
    random.seed(seed)
    items = load_training_data(ROOT / 'data' / 'processed' / 'sft_train.jsonl')
    train_items, val_items = split_stratified(items, val_fraction, seed)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('訓練/驗證筆數:', len(train_items), len(val_items), flush=True)
    print('訓練分布:', dict(Counter(ROUTES[y] for _, y in train_items)), flush=True)
    print('驗證分布:', dict(Counter(ROUTES[y] for _, y in val_items)), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(ROUTES), dtype=torch.float32,
        attn_implementation='eager', ignore_mismatched_sizes=True)
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                     lora_dropout=0.05, target_modules=['q_proj', 'v_proj'],
                     modules_to_save=['score'])
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.to('cuda')
    model.print_trainable_parameters()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in params], lr=lr)

    def collate(rows):
        texts, labels = zip(*rows)
        batch_data = tok(list(texts), padding=True, truncation=True,
                         max_length=max_len, return_tensors='pt')
        batch_data['labels'] = torch.tensor(labels, dtype=torch.long)
        return batch_data

    train_loader = DataLoader(train_items, batch_size=batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_items, batch_size=batch, shuffle=False, collate_fn=collate)

    OUTPUT_V2.mkdir(parents=True, exist_ok=True)
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    history = []
    best_acc = -1.0
    best_loss = float('inf')
    best_epoch = 0
    stale = 0
    steps = 0
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum, train_correct, train_total = 0., 0, 0
        for j, raw in enumerate(train_loader):
            b = {k: v.to('cuda') for k, v in raw.items()}
            out = model(**b)
            loss = out.loss
            if not torch.isfinite(loss).item() or not torch.isfinite(out.logits).all().item():
                raise RuntimeError(f'Epoch {ep}, Batch {j+1}: Forward NaN/Inf')
            group_start = (j // accum) * accum
            group_size = min(accum, len(train_loader) - group_start)
            (loss / group_size).backward()
            n = len(b['labels'])
            train_loss_sum += float(loss.detach()) * n
            train_correct += int((out.logits.detach().argmax(-1) == b['labels']).sum())
            train_total += n
            if (j+1) % accum == 0 or (j+1) == len(train_loader):
                bad_grads = [name for name, p in params if p.grad is not None and not torch.isfinite(p.grad).all().item()]
                if bad_grads:
                    raise RuntimeError(f'Epoch {ep}, Batch {j+1}: 異常梯度 {bad_grads[:3]}')
                norm = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1., error_if_nonfinite=True)
                optimizer.step()
                bad_weights = [name for name, p in params if not torch.isfinite(p).all().item()]
                if bad_weights:
                    raise RuntimeError(f'Epoch {ep}, Batch {j+1}: 異常權重 {bad_weights[:3]}')
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                if steps == 1:
                    print(f'首個 optimizer.step() 通過；梯度裁剪前 norm={float(norm):.4f}', flush=True)

        model.eval()
        val_loss_sum, val_correct, val_total = 0., 0, 0
        with torch.inference_mode():
            for raw in val_loader:
                b = {k: v.to('cuda') for k, v in raw.items()}
                out = model(**b)
                if not torch.isfinite(out.loss).item() or not torch.isfinite(out.logits).all().item():
                    raise RuntimeError(f'Epoch {ep}: 驗證 Loss/Logits NaN/Inf')
                n = len(b['labels'])
                val_loss_sum += float(out.loss) * n
                val_correct += int((out.logits.argmax(-1) == b['labels']).sum())
                val_total += n
        rec = dict(epoch=ep, train_loss=round(train_loss_sum/train_total, 5),
                   train_accuracy=round(train_correct/train_total, 4),
                   val_loss=round(val_loss_sum/val_total, 5),
                   val_accuracy=round(val_correct/val_total, 4))
        history.append(rec)
        print(rec, flush=True)
        # Select on validation accuracy, tie-break on lower validation loss.
        improved = (rec['val_accuracy'] > best_acc + 1e-9 or
                    (abs(rec['val_accuracy']-best_acc) < 1e-9 and rec['val_loss'] < best_loss-1e-6))
        if improved:
            best_acc, best_loss, best_epoch = rec['val_accuracy'], rec['val_loss'], ep
            stale = 0
            model.save_pretrained(OUTPUT_V2)
            tok.save_pretrained(OUTPUT_V2)
            print(f'  已儲存最佳驗證模型：Epoch {ep}', flush=True)
        else:
            stale += 1
            print(f'  驗證表現未改善：{stale}/{patience}', flush=True)
        if stale >= patience:
            print('Early Stopping 啟動', flush=True)
            break

    metadata = dict(type='local_lora_sequence_classifier_v2', not_official_jev=True,
                    base_model=MODEL_ID, routes=list(ROUTES), train_samples=len(train_items),
                    val_samples=len(val_items), val_fraction=val_fraction, seed=seed,
                    best_epoch=best_epoch, best_val_accuracy=best_acc, best_val_loss=best_loss,
                    history=history, optimizer_steps=steps, lr=lr, batch=batch,
                    accum=accum, max_len=max_len, dtype='float32')
    (OUTPUT_V2/'training_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    (RESULTS_V2/'D_v2_history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    get_v2_model.cache_clear()
    print('D-v2 最佳模型：', OUTPUT_V2, 'best epoch:', best_epoch, flush=True)
    return history


@lru_cache(maxsize=1)
def get_v2_model():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import PeftModel
    if not (OUTPUT_V2/'adapter_config.json').exists():
        raise FileNotFoundError('找不到 D-v2 權重，請先訓練')
    tok = AutoTokenizer.from_pretrained(OUTPUT_V2)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(ROUTES), dtype=torch.float32,
        attn_implementation='eager', ignore_mismatched_sizes=True)
    base.config.pad_token_id = tok.pad_token_id
    base = base.to('cuda' if torch.cuda.is_available() else 'cpu')
    model = PeftModel.from_pretrained(base, OUTPUT_V2)
    model.eval()
    return tok, model


def predict_v2(message, image_summary='', context=''):
    import torch
    tok, model = get_v2_model()
    inputs = tok(format_input(message, image_summary, context),
                 return_tensors='pt', truncation=True, max_length=128)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(**inputs).logits.float()[0]
        if not torch.isfinite(logits).all().item():
            raise RuntimeError('D-v2 logits NaN/Inf')
        probs = torch.softmax(logits, -1)
        if not torch.isfinite(probs).all().item():
            raise RuntimeError('D-v2 probabilities NaN/Inf')
        vals = probs.cpu().tolist()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    idx = max(range(len(vals)), key=lambda i: vals[i])
    return dict(route=ROUTES[idx], confidence=float(vals[idx]),
                probabilities=dict(zip(ROUTES, vals)),
                latency_sec=time.perf_counter()-t0)


def benchmark_v2(path=None):
    import pandas as pd
    path = Path(path) if path else ROOT/'data'/'benchmark.csv'
    df = pd.read_csv(path, encoding='utf-8-sig').fillna('')
    required = {'message', 'expected_route'}
    if not required.issubset(df.columns):
        raise ValueError(f'Benchmark 缺少欄位：{required - set(df.columns)}')
    get_v2_model()  # warm up / exclude loading time
    rows = []
    for _, rec in df.iterrows():
        pred = predict_v2(str(rec['message']), context=str(rec.get('context','')))
        rows.append(dict(id=rec.get('id',''), message=rec['message'],
                         expected_route=rec['expected_route'], predicted_route=pred['route'],
                         confidence=pred['confidence'], correct=int(pred['route']==rec['expected_route']),
                         latency_sec=pred['latency_sec']))
    out = pd.DataFrame(rows)
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS_V2/'benchmark_D_v2_results.csv', index=False, encoding='utf-8-sig')
    summary = dict(samples=len(out), accuracy=float(out['correct'].mean()),
                   average_latency_sec=float(out['latency_sec'].mean()),
                   schema_validity=1.0)
    (RESULTS_V2/'benchmark_D_v2_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return out, summary
