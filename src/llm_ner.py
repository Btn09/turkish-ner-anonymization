"""Sıfır eğitim karşılaştırması: yerel LLM'e (Qwen3 14B, Ollama) cümleyi verip varlıkları JSON olarak istemek.
Çıktı, aynı ölçüyle (seqeval) karşılaştırılabilmesi için kelime düzeyinde BIO etiketlerine çevriliyor.

Çalıştırma:  python -m src.llm_ner --adet 300
"""
import argparse
import json
import os
import time

import requests
from seqeval.metrics import classification_report, f1_score

from .veri import KOK, TURLER_TR, oku

OLLAMA = os.environ.get("OLLAMA_ADRES", "http://localhost:11434")
TUR_ACIKLAMA = "\n".join(f"- {k}: {v}" for k, v in TURLER_TR.items())
ISTEM = """Aşağıdaki Türkçe cümledeki adlandırılmış varlıkları bul.

Varlık türleri:
{turler}

Kurallar: Varlığı cümlede geçtiği haliyle (ekleriyle birlikte, kelime kelime aynen) yaz. Emin olmadığın şeyleri ekleme.
Sadece şu JSON'u döndür: {{"varliklar": [{{"metin": "...", "tur": "PERSON"}}]}}

Cümle: {cumle}"""


def bio_cevir(kelimeler, varliklar):
    etiket = ["O"] * len(kelimeler)
    for v in varliklar:
        parca = str(v.get("metin", "")).split()
        tur = v.get("tur")
        if not parca or tur not in TURLER_TR:
            continue
        for i in range(len(kelimeler) - len(parca) + 1):
            if kelimeler[i:i + len(parca)] == parca and all(e == "O" for e in etiket[i:i + len(parca)]):
                etiket[i] = f"B-{tur}"
                for j in range(i + 1, i + len(parca)):
                    etiket[j] = f"I-{tur}"
                break
    return etiket


def llm_varliklar(cumle, model="qwen3:14b"):
    govde = {"model": model, "stream": False, "think": False, "format": "json", "options": {"temperature": 0},
             "messages": [{"role": "user", "content": ISTEM.format(turler=TUR_ACIKLAMA, cumle=cumle)}]}
    r = requests.post(f"{OLLAMA}/api/chat", json=govde, timeout=120)
    r.raise_for_status()
    try:
        return json.loads(r.json()["message"]["content"]).get("varliklar", [])
    except (json.JSONDecodeError, AttributeError):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adet", type=int, default=300)
    ap.add_argument("--model", default="qwen3:14b")
    args = ap.parse_args()
    test = oku("test")[: args.adet]
    llm_varliklar("Ankara güzel bir şehir .", args.model)  # modeli belleğe yükle
    tahmin, bas = [], time.time()
    for kelimeler, _ in test:
        tahmin.append(bio_cevir(kelimeler, llm_varliklar(" ".join(kelimeler), args.model)))
    sure = (time.time() - bas) / len(test)
    gercek = [e for _, e in test]
    rapor = classification_report(gercek, tahmin, output_dict=True, zero_division=0)
    sonuc = {"model": f"{args.model} (sıfır eğitim)", "cumle": len(test), "test_f1": f1_score(gercek, tahmin),
             "test_cumle_basi_ms": round(sure * 1000), "turler": {k: {m: round(float(v), 4) for m, v in r.items()}
                                                                for k, r in rapor.items()}}
    (KOK / "degerlendirme" / "sonuc_llm.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(f"{sonuc['model']}: F1 {sonuc['test_f1']:.4f} | {sonuc['test_cumle_basi_ms']} ms/cümle ({len(test)} cümle)")


if __name__ == "__main__":
    main()
