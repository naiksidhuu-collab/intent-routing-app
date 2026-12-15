"""Fine-tune DistilBERT on CLINC150 (plus) and export model + OOS threshold. Run on a Colab GPU."""
import copy, hashlib, json, shutil, numpy as np, torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

SEED, LR, EPOCHS, BS, MAXLEN = 42, 3e-5, 3, 16, 64   # Milestone 2 "Experiment 2"
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ds = load_dataset("clinc/clinc_oos", "plus")
names = ds["train"].features["intent"].names
OOS = names.index("oos")
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = ds.map(lambda b: {**tok(b["text"], truncation=True, max_length=MAXLEN), "labels": b["intent"]},
             batched=True, remove_columns=ds["train"].column_names)
col = DataCollatorWithPadding(tok, return_tensors="pt")
loader = lambda s, sh: DataLoader(enc[s], batch_size=BS, shuffle=sh, collate_fn=col)
tr, va, te = loader("train", True), loader("validation", False), loader("test", False)
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=len(names)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
steps = len(tr) * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

@torch.no_grad()
def evaluate(dl):
    model.eval(); loss, probs, ys = 0.0, [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        o = model(**b); loss += o.loss.item() * len(b["labels"])
        probs.append(torch.softmax(o.logits, -1).cpu()); ys.append(b["labels"].cpu())
    return loss / len(dl.dataset), torch.cat(probs).numpy(), torch.cat(ys).numpy()

def metrics(p, y, t):
    conf, arg = p.max(1), p.argmax(1)
    reject = (arg == OOS) | (conf < t)
    final = np.where(reject, OOS, arg)
    pr, rc, f1, _ = precision_recall_fscore_support(y == OOS, reject, average="binary", zero_division=0)
    ins = y != OOS
    return dict(threshold=round(float(t), 2), accuracy=accuracy_score(y, final),
                in_scope_accuracy=accuracy_score(y[ins], final[ins]),
                oos_precision=pr, oos_recall=rc, oos_f1=f1)

best, best_loss = None, 1e9
for ep in range(EPOCHS):
    model.train()
    for b in tr:
        b = {k: v.to(dev) for k, v in b.items()}
        model(**b).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
    vl, vp, vy = evaluate(va)
    print(f"epoch {ep+1} val_loss {vl:.4f} val_acc {(vp.argmax(1)==vy).mean():.4f}")
    if vl < best_loss:
        best_loss, best = vl, copy.deepcopy(model.state_dict())
model.load_state_dict(best)

_, vp, vy = evaluate(va)
sweep = [metrics(vp, vy, t) for t in np.arange(0.5, 0.91, 0.05)]
chosen = max(sweep, key=lambda m: m["oos_f1"])
_, tp, ty = evaluate(te)
result = dict(chosen_threshold=chosen["threshold"], validation_sweep=sweep, validation=chosen,
              test=metrics(tp, ty, chosen["threshold"]),
              config=dict(lr=LR, epochs=EPOCHS, batch=BS, max_len=MAXLEN, seed=SEED))
print(json.dumps(result, indent=1, default=float))

shutil.rmtree("model", ignore_errors=True)
model.cpu().save_pretrained("model"); tok.save_pretrained("model")
json.dump(dict(threshold=chosen["threshold"], oos_label=OOS, labels=names), open("model/threshold.json", "w"))
json.dump(result, open("metrics.json", "w"), indent=1, default=float)
# parity samples: notebook-side predictions the app must reproduce
model.to(dev).eval(); texts = ds["validation"]["text"][:40:2]
x = tok(texts, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
with torch.no_grad(): p = torch.softmax(model(**x).logits, -1).cpu()
json.dump([dict(text=t, intent=names[int(i)], confidence=float(c)) for t, c, i in zip(texts, *p.max(1))],
          open("parity_samples.json", "w"), indent=1)
shutil.make_archive("model", "zip", ".", "model")
h = hashlib.sha256(open("model.zip", "rb").read()).hexdigest()
open("MODEL.sha256", "w").write(h + "\n")
print("model.zip sha256", h)
