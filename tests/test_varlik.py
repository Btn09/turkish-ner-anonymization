from fastapi.testclient import TestClient

import api.app as uygulama
from src.llm_ner import bio_cevir
from src.varlik import anonimlestir

METIN = "Ayşe Demir İstanbul'da Mehmet Kaya ile görüştü. Ayşe Demir'e 500 TL ödendi."


def varlik(metin, parca, tur, baslangic=0):
    bas = metin.index(parca, baslangic)
    return {"metin": parca, "tur": tur, "tur_tr": tur.lower(), "bas": bas, "son": bas + len(parca)}


VARLIKLAR = [varlik(METIN, "Ayşe Demir", "PERSON"), varlik(METIN, "İstanbul'da", "GPE"),
             varlik(METIN, "Mehmet Kaya", "PERSON"), varlik(METIN, "Ayşe Demir'e", "PERSON", 30),
             varlik(METIN, "500 TL", "MONEY")]


def test_anonimlestirme_tutarli_numara_ve_ek():
    a = anonimlestir(METIN, VARLIKLAR)
    assert a == "[KİŞİ-1] [YER-1]'da [KİŞİ-2] ile görüştü. [KİŞİ-1]'e 500 TL ödendi."


def test_anonimlestirme_secilen_turler():
    a = anonimlestir(METIN, VARLIKLAR, {"MONEY": "TUTAR"})
    assert "Ayşe Demir" in a and "[TUTAR-1]" in a


def test_bio_cevir():
    kelimeler = ["Mustafa", "Kemal", "Ankara'ya", "geldi", "."]
    e = bio_cevir(kelimeler, [{"metin": "Mustafa Kemal", "tur": "PERSON"}, {"metin": "Ankara'ya", "tur": "GPE"},
                              {"metin": "olmayan", "tur": "ORG"}, {"metin": "geldi", "tur": "BILINMEYEN"}])
    assert e == ["B-PERSON", "I-PERSON", "B-GPE", "O", "O"]


class SahteTanici:
    def varliklar(self, metin):
        return [v for v in VARLIKLAR] if metin == METIN else []


def test_api(monkeypatch):
    monkeypatch.setattr(uygulama, "tanici_olustur", lambda: SahteTanici())
    with TestClient(uygulama.app) as c:
        assert len(c.post("/varliklar", json={"metin": METIN}).json()) == 5
        r = c.post("/anonimlestir", json={"metin": METIN}).json()
        assert r["gizlenen"] == 4 and "Ayşe" not in r["anonim_metin"]
        r = c.post("/anonimlestir", json={"metin": METIN, "turler": ["MONEY"]}).json()
        assert r["gizlenen"] == 1 and "[PARA-1]" in r["anonim_metin"]
        assert c.post("/anonimlestir", json={"metin": METIN, "turler": ["XYZ"]}).status_code == 422
        assert c.post("/varliklar", json={"metin": ""}).status_code == 422
