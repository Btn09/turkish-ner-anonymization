"""Tür bazında F1 grafiği.  Çalıştırma: python -m src.grafikler"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .veri import KOK, TURLER_TR  # noqa: E402

DOSYALAR = [("berturk", "BERTurk"), ("xlm-roberta", "XLM-RoBERTa"), ("llm", "Qwen3 14B, sıfır eğitim, ilk 300 cümle")]


def main():
    sonuclar = {ad: json.loads((KOK / "degerlendirme" / f"sonuc_{d}.json").read_text(encoding="utf-8"))
                for d, ad in DOSYALAR}
    berturk = sonuclar["BERTurk"]["turler"]
    turler = sorted((t for t in TURLER_TR if t in berturk), key=lambda t: -berturk[t]["support"])
    x = np.arange(len(turler))
    fig, eksen = plt.subplots(figsize=(13, 4.8))
    for i, (ad, s) in enumerate(sonuclar.items()):
        eksen.bar(x + (i - 1) * 0.27, [s["turler"].get(t, {}).get("f1-score", 0) for t in turler], 0.27,
                  label=f"{ad} (F1 {s['test_f1']:.3f})")
    eksen.set_xticks(x, [f"{TURLER_TR[t]}\n({berturk[t]['support']:.0f})" for t in turler], fontsize=8)
    eksen.set_ylabel("F1")
    eksen.set_ylim(0, 1.05)
    eksen.grid(axis="y", alpha=0.3)
    eksen.legend(fontsize=8)
    eksen.set_title("Tür bazında F1 (test; parantez içinde testteki varlık sayısı)")
    plt.tight_layout()
    (KOK / "degerlendirme" / "grafikler").mkdir(exist_ok=True)
    plt.savefig(KOK / "degerlendirme" / "grafikler" / "tur_f1.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
