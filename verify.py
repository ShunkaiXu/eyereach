"""CLIP second opinion on YOLO detections: "YOLO finds it, CLIP double-checks it".

YOLO is fast but sometimes confident and wrong (a screwdriver called "TV remote"). For each detected box we
ask CLIP which description fits the crop best, among the things we care about AND common look-alikes that
we don't (screwdriver, cable, pen...). If CLIP clearly thinks it's something else, the detection is dropped.

Uses the same local CLIP model as personal items (personal.get_encoder), plus its text encoder.
"""
import threading

import numpy as np

DISTRACTORS = ["screwdriver", "cable", "charger", "pen", "marker", "keyboard", "laptop", "computer mouse",
               "paper", "cardboard box", "plastic bag", "hand", "person", "chair", "table", "wall", "floor",
               "tool", "wire", "power strip", "notebook", "folder", "headphones", "watch", "wallet", "key"]
TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a {} on a table."]
SYNONYMS = {"cup": ["cup", "mug", "paper cup", "coffee cup"], "water bottle": ["water bottle", "bottle", "thermos"],
            "glass": ["glass", "drinking glass"], "phone": ["phone", "smartphone", "mobile phone"],
            "TV remote": ["remote control", "TV remote"], "book": ["book", "notebook"],
            "glasses": ["glasses", "eyeglasses"], "tissues": ["tissue box", "tissues"],
            "food": ["food", "snack", "fruit", "sandwich"]}


class Verifier:
    def __init__(self, labels, min_prob=0.20, device=None):
        """labels: the names we detect (friendly names, e.g. 'water bottle', 'cup', 'phone')."""
        from personal import get_encoder
        self.enc = get_encoder(device)                       # raises if the CLIP weights are missing
        self.min_prob = float(min_prob)
        self.labels = list(dict.fromkeys(labels))
        # every phrase we score, and which of our names it belongs to (None = a look-alike we don't want)
        self.phrases, self.owner = [], []
        for n in self.labels:
            for syn in SYNONYMS.get(n, [n]):
                self.phrases.append(syn)
                self.owner.append(n)
        taken = {p.lower() for p in self.phrases}
        for d in DISTRACTORS:
            if d.lower() not in taken:
                self.phrases.append(d)
                self.owner.append(None)
        self.all = self.phrases
        self.drop_prob = 0.5          # drop only if CLIP is this sure it's a look-alike...
        self.lock = threading.Lock()
        self.text = self._embed_text(self.phrases)

    def _embed_text(self, names):
        import open_clip
        import torch
        model = self.enc._model
        tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
        feats = []
        with torch.inference_mode():
            for n in names:
                t = tok([tpl.format(n) for tpl in TEMPLATES]).to(self.enc.device)
                f = torch.nn.functional.normalize(model.encode_text(t).float(), dim=-1).mean(0)
                feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.stack(feats).astype(np.float32)

    def check(self, crops, claimed):
        """For each crop + claimed name: (keep, clip_best_name, prob_of_claimed)."""
        if not crops:
            return []
        with self.lock:
            img = self.enc.encode(crops)
        logits = 100.0 * img @ self.text.T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        out = []
        owner = np.array([o or "" for o in self.owner])
        for i, name in enumerate(claimed):
            j = int(p[i].argmax())
            best = self.phrases[j]
            if name not in self.labels:
                out.append((True, best, 1.0))
                continue
            pc = float(p[i][owner == name].sum())            # all synonyms of the claimed name together
            confident_lookalike = self.owner[j] is None and float(p[i, j]) >= self.drop_prob
            keep = not (confident_lookalike and pc < self.min_prob)   # ...and the claimed name is unlikely
            out.append((keep, best, round(pc, 2)))
        return out
