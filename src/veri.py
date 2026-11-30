"""Türkçe WikiNER (Turkish NLP Suite): Vikipedi'den 20 bin cümle, 19 varlık türü (OntoNotes etiket seti + unvan)."""
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data" / "turkish-wikiNER"

ETIKETLER = [s.strip() for s in (VERI / "tags.lst").read_text(encoding="utf-8").split("\n") if s.strip()] \
    if (VERI / "tags.lst").exists() else []

TURLER_TR = {
    "PERSON": "kişi", "ORG": "kurum", "GPE": "ülke/şehir", "LOC": "yer", "FAC": "yapı", "NORP": "milliyet/grup",
    "DATE": "tarih", "TIME": "saat", "MONEY": "para", "PERCENT": "yüzde", "CARDINAL": "sayı", "ORDINAL": "sıra",
    "QUANTITY": "miktar", "EVENT": "olay", "LAW": "kanun", "LANGUAGE": "dil", "PRODUCT": "ürün",
    "WORK_OF_ART": "eser", "TITLE": "unvan",
}


def oku(bolum):
    """(kelime listesi, BIO etiket listesi) çiftleri."""
    d = pd.read_parquet(VERI / "data" / f"{bolum}-00000-of-00001.parquet")
    return [(list(k), [ETIKETLER[i] for i in e]) for k, e in zip(d["tokens"], d["tags"])]
