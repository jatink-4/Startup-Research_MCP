"""
explainability.py – SHAP-based token-level explanations for the DistilBERT classifier.

Returns per-token importance scores that the frontend uses to highlight
suspicious phrases in the input text.
"""

import re
import numpy as np
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class FakeNewsExplainer:
    """Wraps a DistilBERT model and provides SHAP token attributions."""

    def __init__(self, model: DistilBertForSequenceClassification,
                 tokenizer: DistilBertTokenizer, device: torch.device):
        self.model     = model
        self.tokenizer = tokenizer
        self.device    = device
        self._explainer = None

    # ── internal predict fn expected by SHAP ─────────────────────────────────
    def _predict(self, texts):
        enc = self.tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=512, return_tensors="pt"
        )
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )
        return _softmax(out.logits.cpu().numpy())   # shape (N, 2)

    # ── lazy init SHAP explainer ──────────────────────────────────────────────
    def _get_explainer(self):
        if self._explainer is None:
            if not SHAP_AVAILABLE:
                return None
            masker = shap.maskers.Text(tokenizer=r"\W+")
            self._explainer = shap.Explainer(self._predict, masker, output_names=["Real","Fake"])
        return self._explainer

    # ── public API ────────────────────────────────────────────────────────────
    def explain(self, text: str, top_k: int = 10) -> dict:
        """
        Returns:
            {
              "highlighted_tokens": [{"token": str, "score": float, "is_suspicious": bool}],
              "top_suspicious_phrases": [str],
              "method": "shap" | "gradient_fallback"
            }
        """
        explainer = self._get_explainer()
        if explainer is not None:
            try:
                sv = explainer([text])          # shap.Explanation
                tokens = sv.data[0]             # list of word-strings
                scores = sv.values[0][:, 1]     # SHAP for "Fake" class

                # Normalise to [-1, 1]
                max_abs = max(abs(scores).max(), 1e-9)
                norm    = scores / max_abs

                highlighted = [
                    {"token": t, "score": float(s), "is_suspicious": float(s) > 0.15}
                    for t, s in zip(tokens, norm)
                ]
                top_phrases = [
                    h["token"] for h in sorted(highlighted, key=lambda x: x["score"], reverse=True)
                    if h["is_suspicious"]
                ][:top_k]
                return {"highlighted_tokens": highlighted,
                        "top_suspicious_phrases": top_phrases,
                        "method": "shap"}
            except Exception:
                pass   # fall through to gradient method

        # ── gradient-based fallback (no SHAP dependency) ─────────────────────
        return self._gradient_explain(text, top_k)

    def _gradient_explain(self, text: str, top_k: int) -> dict:
        enc = self.tokenizer(
            text, truncation=True, padding=True,
            max_length=512, return_tensors="pt"
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        embeddings = self.model.distilbert.embeddings(input_ids)
        embeddings.retain_grad()

        self.model.eval()
        out = self.model(inputs_embeds=embeddings, attention_mask=attention_mask)
        fake_prob = torch.softmax(out.logits, dim=-1)[0, 1]
        fake_prob.backward()

        grads     = embeddings.grad[0].abs().mean(dim=-1).cpu().numpy()
        tokens    = self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
        max_g     = grads.max() or 1e-9
        norm      = grads / max_g

        # strip special tokens
        highlighted = [
            {"token": t, "score": float(s), "is_suspicious": float(s) > 0.4}
            for t, s in zip(tokens, norm)
            if t not in ("[CLS]", "[SEP]", "[PAD]")
        ]
        top_phrases = [
            h["token"].replace("##", "") for h in
            sorted(highlighted, key=lambda x: x["score"], reverse=True)
            if h["is_suspicious"]
        ][:top_k]

        return {"highlighted_tokens": highlighted,
                "top_suspicious_phrases": top_phrases,
                "method": "gradient_fallback"}


# ── Linguistic red-flag heuristics ────────────────────────────────────────────
SENSATIONAL_PATTERNS = [
    r"\b(BREAKING|EXCLUSIVE|SHOCKING|BOMBSHELL|EXPOSED|COVER.?UP)\b",
    r"\b(they don'?t want you to know|mainstream media won'?t)\b",
    r"\b(100%|proven|guaranteed|definitive)\b",
    r"(!{2,}|\?{2,})",                       # multiple ! or ?
    r"\b(deep state|new world order|globalist|satanic)\b",
    r"\b(miracle cure|secret remedy|doctors hate)\b",
    r"[A-Z]{4,}",                             # runs of CAPS
]

def get_linguistic_flags(text: str) -> list[str]:
    """Return list of human-readable red flags found in text."""
    flags = []
    for pat in SENSATIONAL_PATTERNS:
        matches = re.findall(pat, text, re.IGNORECASE)
        if matches:
            flags.extend(str(m) for m in matches)
    return list(set(flags))[:8]
