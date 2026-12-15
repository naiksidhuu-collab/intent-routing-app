import json
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "model"
MAX_CHARS = 500
MAX_TOKENS = 64          # same truncation as training


class Router:
    def __init__(self, model_dir=MODEL_DIR):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        cfg = json.loads((Path(model_dir) / "threshold.json").read_text())
        self.threshold, self.labels, self.oos = cfg["threshold"], cfg["labels"], cfg["oos_label"]

    @torch.inference_mode()
    def route(self, text: str) -> dict:
        x = self.tok(text, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        conf, idx = torch.softmax(self.model(**x).logits[0], -1).max(0)
        idx, conf = int(idx), float(conf)
        routed = idx != self.oos and conf >= self.threshold
        return {"intent": self.labels[idx], "confidence": round(conf, 4),
                "routed": routed, "threshold": self.threshold}
