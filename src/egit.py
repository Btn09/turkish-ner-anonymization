"""BERT tabanlı modelleri varlık tanıma için ince ayarla eğitir.

Örnek:
    python -m src.egit --taban data/taban/bert-base-turkish-cased --ad berturk
    python -m src.egit --taban data/taban/xlm-roberta-base --ad xlm-roberta --ogrenme 3e-5
"""
import argparse
import json
import time

import torch
from seqeval.metrics import classification_report, f1_score
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

from .veri import ETIKETLER, KOK, oku

ID = {e: i for i, e in enumerate(ETIKETLER)}


class Veri(torch.utils.data.Dataset):
    """Kelime düzeyindeki etiketi her kelimenin ilk alt parçasına veriyorum, diğer parçalar kayba katılmıyor (-100)."""

    def __init__(self, ornekler, tokenizer):
        self.kodlar = []
        for kelimeler, etiketler in ornekler:
            k = tokenizer(kelimeler, is_split_into_words=True, truncation=True, max_length=256)
            onceki, hedef = None, []
            for w in k.word_ids():
                hedef.append(-100 if w is None or w == onceki else ID[etiketler[w]])
                onceki = w
            k["labels"] = hedef
            self.kodlar.append(k)

    def __len__(self):
        return len(self.kodlar)

    def __getitem__(self, i):
        return self.kodlar[i]


def etiketlere_cevir(tahmin, etiket):
    tahmin = tahmin.argmax(-1)
    t, g = [], []
    for p, l in zip(tahmin, etiket):
        maske = l != -100
        t.append([ETIKETLER[i] for i in p[maske]])
        g.append([ETIKETLER[i] for i in l[maske]])
    return t, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taban", required=True)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--tur", type=int, default=4)
    ap.add_argument("--ogrenme", type=float, default=5e-5)
    ap.add_argument("--grup", type=int, default=32)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.taban)
    egitim, dogrulama, test = (Veri(oku(b), tokenizer) for b in ("train", "validation", "test"))
    model = AutoModelForTokenClassification.from_pretrained(
        args.taban, num_labels=len(ETIKETLER), id2label=dict(enumerate(ETIKETLER)), label2id=ID)

    def olc(p):
        t, g = etiketlere_cevir(p.predictions, p.label_ids)
        return {"f1": f1_score(g, t)}

    cikti = KOK / "models" / args.ad
    ayar = TrainingArguments(
        output_dir=str(KOK / "data" / "egitim" / args.ad), num_train_epochs=args.tur, learning_rate=args.ogrenme,
        per_device_train_batch_size=args.grup, per_device_eval_batch_size=64, warmup_ratio=0.1, weight_decay=0.01,
        lr_scheduler_type="linear", bf16=True, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", logging_steps=100, report_to=[], seed=0,
        dataloader_num_workers=0)
    egitici = Trainer(model=model, args=ayar, train_dataset=egitim, eval_dataset=dogrulama,
                      data_collator=DataCollatorForTokenClassification(tokenizer), compute_metrics=olc)
    bas = time.time()
    egitici.train()
    sure = time.time() - bas

    bas = time.time()
    p = egitici.predict(test)
    test_sure = time.time() - bas
    t, g = etiketlere_cevir(p.predictions, p.label_ids)
    rapor = classification_report(g, t, output_dict=True, zero_division=0)
    sonuc = {"model": args.ad, "test_f1": f1_score(g, t), "egitim_dk": round(sure / 60, 1),
             "test_cumle_basi_ms": round(test_sure / len(test) * 1000, 2),
             "dogrulama": [x for x in egitici.state.log_history if "eval_f1" in x],
             "turler": {k: {m: round(float(v), 4) for m, v in r.items()} for k, r in rapor.items()}}
    (KOK / "degerlendirme").mkdir(exist_ok=True)
    (KOK / "degerlendirme" / f"sonuc_{args.ad}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2),
                                                                  encoding="utf-8")
    egitici.save_model(str(cikti))
    tokenizer.save_pretrained(str(cikti))
    print(f"{args.ad}: test F1 {sonuc['test_f1']:.4f} | eğitim {sonuc['egitim_dk']} dk | "
          f"{sonuc['test_cumle_basi_ms']} ms/cümle", flush=True)
    print({k: round(v["f1-score"], 3) for k, v in rapor.items() if k in ("PERSON", "ORG", "GPE", "DATE", "MONEY")})


if __name__ == "__main__":
    main()
