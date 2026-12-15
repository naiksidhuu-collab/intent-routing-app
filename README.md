# Customer-Support Intent Routing with Out-of-Scope Detection

Student: Siddu Boda (A00105681) | CMP020L016 Deep Learning Applications | Project 26, Milestone 3

A Flask web app around a DistilBERT model fine-tuned on CLINC150 (plus). It routes a customer-support
message to one of 150 intents, or declines politely when the message is out of scope (softmax
confidence below a threshold chosen on the validation set, or the model's own `oos` class).

## Run it (Codespaces, easiest)
Open the repo in a GitHub Codespace (Code > Codespaces > Create). It installs the packages, downloads the model and starts the app on port 5000.
If the app is not running after a restart, run `bash start.sh` in the terminal, then open the forwarded port 5000.
Live demo (while the Codespace is running): https://symmetrical-disco-gxw6g496764qf7p7-5000.app.github.dev

## Run it locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fetch_model.py        # downloads model.zip from the v1 release, checks SHA-256
python app.py                # http://localhost:5000
python -m pytest -q -s tests # 14 tests
```

## API
`POST /api/route` with `{"text": "..."}` returns `intent`, `confidence`, `routed`, `threshold`, `reply`.
Empty, non-string, non-JSON or over-500-character input returns HTTP 400.

## Model and results
DistilBERT (distilbert-base-uncased), lr 3e-5, batch 16, 3 epochs, max length 64, seed 42 (Milestone 2 Experiment 2).
Best checkpoint by validation loss. Threshold swept 0.50 to 0.90 on validation, chosen by OOS F1: **0.5**.

| Split | Accuracy | In-scope acc. | OOS precision | OOS recall | OOS F1 |
|---|---|---|---|---|---|
| Validation | 93.45% | 93.57% | 46.63% | 90.00% | 61.43% |
| Test (measured once) | 90.84% | 92.84% | 80.83% | 81.80% | 81.31% |

`export_model.py` reproduces the training on a Colab GPU. Full numbers are in `metrics.json`.
CPU latency measured by the test suite: median about 18 ms per message.
