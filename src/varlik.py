"""Eğitilmiş modelle metinden varlık çıkarma ve KVKK'ya uygun anonimleştirme. API ve demo bunu kullanıyor."""
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

KOK = Path(__file__).resolve().parent.parent
MODEL_YOLU = os.environ.get("MODEL_YOLU", str(KOK / "models" / "berturk"))
TURLER_TR = {
    "PERSON": "kişi", "ORG": "kurum", "GPE": "ülke/şehir", "LOC": "yer", "FAC": "yapı", "NORP": "milliyet/grup",
    "DATE": "tarih", "TIME": "saat", "MONEY": "para", "PERCENT": "yüzde", "CARDINAL": "sayı", "ORDINAL": "sıra",
    "QUANTITY": "miktar", "EVENT": "olay", "LAW": "kanun", "LANGUAGE": "dil", "PRODUCT": "ürün",
    "WORK_OF_ART": "eser", "TITLE": "unvan",
}
# Anonimleştirmede varsayılan olarak gizlenen türler: kişiyi doğrudan ya da dolaylı olarak tanımlayabilecekler
KISISEL_TURLER = {"PERSON": "KİŞİ", "ORG": "KURUM", "GPE": "YER", "LOC": "YER", "FAC": "YER", "DATE": "TARİH"}
KELIME = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


class VarlikTanici:
    def __init__(self, yol=MODEL_YOLU, cihaz=None):
        self.cihaz = cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(yol)
        self.model = AutoModelForTokenClassification.from_pretrained(yol).to(self.cihaz).eval()
        self.etiketler = self.model.config.id2label

    @torch.no_grad()
    def varliklar(self, metin):
        """[{'metin', 'tur', 'bas', 'son'}] karakter konumlarıyla."""
        kelimeler = [(m.group(), m.start(), m.end()) for m in KELIME.finditer(metin)]
        if not kelimeler:
            return []
        k = self.tokenizer([w for w, _, _ in kelimeler], is_split_into_words=True, truncation=True,
                           max_length=512, return_tensors="pt")
        tahmin = self.model(**{a: b.to(self.cihaz) for a, b in k.items()}).logits[0].argmax(-1).tolist()
        kelime_etiketi, onceki = {}, None
        for i, w in enumerate(k.word_ids()):
            if w is not None and w != onceki:   # her kelimenin ilk parçasının etiketi
                kelime_etiketi[w] = self.etiketler[tahmin[i]]
            onceki = w
        sonuc = []
        for i, (_, bas, son) in enumerate(kelimeler):
            e = kelime_etiketi.get(i, "O")
            if e == "O":
                continue
            tur = e[2:]
            if e.startswith("I-") and sonuc and sonuc[-1]["tur"] == tur and sonuc[-1]["_son_kelime"] == i - 1:
                sonuc[-1]["son"], sonuc[-1]["_son_kelime"] = son, i
            else:
                sonuc.append({"tur": tur, "bas": bas, "son": son, "_son_kelime": i})
        for v in sonuc:
            v["metin"] = metin[v["bas"]:v["son"]]
            v["tur_tr"] = TURLER_TR.get(v["tur"], v["tur"])
            del v["_son_kelime"]
        return sonuc


def anonimlestir(metin, varliklar, turler=KISISEL_TURLER):
    """Seçilen türleri [KİŞİ-1], [KURUM-2] gibi etiketlerle değiştirir. Aynı kişi metinde her geçtiğinde aynı numarayı
    alıyor; böylece anonim metin hâlâ okunabilir ("[KİŞİ-1], [KİŞİ-2]'ye ... dedi")."""
    numaralar, sayac, parcalar, son = {}, {}, [], 0
    for v in sorted(varliklar, key=lambda x: x["bas"]):
        if v["tur"] not in turler:
            continue
        etiket = turler[v["tur"]]
        # Ekleri ayır: "Ahmet'e" -> kök "Ahmet", ek "'e"
        kok, ek = re.match(r"(.+?)(['’]\w+)?$", v["metin"]).groups()
        anahtar = (etiket, kok.lower())
        if anahtar not in numaralar:
            sayac[etiket] = sayac.get(etiket, 0) + 1
            numaralar[anahtar] = sayac[etiket]
        parcalar += [metin[son:v["bas"]], f"[{etiket}-{numaralar[anahtar]}]{ek or ''}"]
        son = v["son"]
    parcalar.append(metin[son:])
    return "".join(parcalar)
