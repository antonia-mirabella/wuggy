"""Neural syllabifier: a character-level recurrent tagger (RNN, GRU or LSTM).

For every character the network predicts whether a syllable break follows it.
Partial DOOM annotations are used through a masked loss (positions labelled -1 are ignored).

Usage:
  python -I 04_train_syllabifier.py <gold_dir> <out_dir> [--cell lstm|gru|rnn] [--uni] [--no-partial]
                                    [--hidden 128] [--layers 2] [--seed 1] [--tag NAME]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from romanian import LETTERS  # noqa: E402

ALPHABET = sorted(LETTERS)
PAD = 0
CHAR2IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}      # 0 is padding


def read_split(path, keep_partial=True):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, labs = line.rstrip("\n").split("\t")
            labels = [int(x) for x in labs.split()]
            if not keep_partial and -1 in labels:
                continue
            items.append((w, labels))
    return items


class SyllableDataset(Dataset):
    """(word, per-character break labels) pairs, returned as index and label tensors."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        w, labels = self.items[idx]
        x = torch.tensor([CHAR2IDX.get(c, PAD) for c in w], dtype=torch.long)
        y = torch.tensor(labels, dtype=torch.float)
        return x, y


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    X = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=PAD)
    Y = nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=-1.0)
    return X, Y, lengths


class CharTagger(nn.Module):
    def __init__(self, n_chars, emb=32, hidden=128, layers=2, cell="lstm", bidirectional=True, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=PAD)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.rnn = rnn_cls(emb, hidden, num_layers=layers, batch_first=True,
                           bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, X, lengths):
        e = self.emb(X)
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=X.size(1))
        return self.out(h).squeeze(-1)                 # logits: break after char i


def predict_labels(model, words, batch_size=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(words), batch_size):
            chunk = words[i:i + batch_size]
            xs = [torch.tensor([CHAR2IDX.get(c, PAD) for c in w]) for w in chunk]
            lengths = torch.tensor([len(x) for x in xs])
            X = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=PAD)
            p = torch.sigmoid(model(X, lengths))
            for k, w in enumerate(chunk):
                lab = (p[k, :len(w)] > 0.5).long().tolist()
                lab[-1] = 0
                preds.append(lab)
    return preds


def score(gold_items, pred_labels):
    """Word accuracy (exact match) and syllable-boundary precision/recall/F1."""
    exact = tp = fp = fn = 0
    for (w, g), p in zip(gold_items, pred_labels):
        exact += int(g == p)
        for a, b in zip(g, p):
            tp += int(a == 1 and b == 1)
            fp += int(a == 0 and b == 1)
            fn += int(a == 1 and b == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"word_acc": exact / len(gold_items), "boundary_p": prec, "boundary_r": rec, "boundary_f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--cell", default="lstm", choices=["lstm", "gru", "rnn"])
    ap.add_argument("--uni", action="store_true", help="unidirectional (left-to-right only)")
    ap.add_argument("--no-partial", action="store_true", help="ignore partial DOOM annotations")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    gold = Path(a.gold_dir)
    train = read_split(gold / "split_train.tsv", keep_partial=not a.no_partial)
    dev = read_split(gold / "split_dev.tsv")
    test = read_split(gold / "split_test.tsv")
    tag = a.tag or f"{a.cell}{'-uni' if a.uni else '-bi'}{'-nopartial' if a.no_partial else ''}-s{a.seed}"
    out = Path(a.out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(SyllableDataset(train), batch_size=a.batch, shuffle=True, collate_fn=collate)
    model = CharTagger(len(ALPHABET) + 1, hidden=a.hidden, layers=a.layers, cell=a.cell,
                       bidirectional=not a.uni)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best, best_epoch, history = -1.0, 0, []
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for X, Y, lengths in loader:
            logits = model(X, lengths)
            mask = (Y >= 0).float()
            loss = (bce(logits, Y.clamp(min=0)) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # guards against exploding gradients
            opt.step()
            total += loss.item() * mask.sum().item()
            count += mask.sum().item()
        dev_scores = score(dev, predict_labels(model, [w for w, _ in dev]))
        sched.step(dev_scores["word_acc"])
        history.append({"epoch": epoch, "train_loss": total / count, **dev_scores})
        print(f"[{tag}] epoch {epoch:2d} loss {total / count:.4f} dev word_acc {dev_scores['word_acc']:.4f} "
              f"f1 {dev_scores['boundary_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if dev_scores["word_acc"] > best:
            best, best_epoch = dev_scores["word_acc"], epoch
            torch.save(model.state_dict(), out / "model.pt")
        elif epoch - best_epoch >= a.patience:
            break

    model.load_state_dict(torch.load(out / "model.pt"))
    test_pred = predict_labels(model, [w for w, _ in test])
    result = {"tag": tag, "config": vars(a), "best_epoch": best_epoch,
              "n_params": sum(p.numel() for p in model.parameters()),
              "train_size": len(train), "seconds": round(time.time() - t0),
              "dev": score(dev, predict_labels(model, [w for w, _ in dev])),
              "test": score(test, test_pred), "history": history}
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with open(out / "test_predictions.tsv", "w", encoding="utf-8") as f:
        for (w, g), p in zip(test, test_pred):
            f.write(f"{w}\t{' '.join(map(str, g))}\t{' '.join(map(str, p))}\n")
    print(json.dumps({k: result[k] for k in ("tag", "best_epoch", "n_params", "dev", "test")}, indent=1))


if __name__ == "__main__":
    main()
