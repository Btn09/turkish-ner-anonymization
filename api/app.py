"""Türkçe varlık tanıma ve anonimleştirme servisi.

Çalıştırma:  uvicorn api.app:app
Dokümantasyon: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.varlik import KISISEL_TURLER, TURLER_TR, VarlikTanici, anonimlestir


class Metin(BaseModel):
    metin: str = Field(min_length=1, max_length=20000)


class AnonimIstek(Metin):
    turler: list[str] | None = Field(None, description="Gizlenecek türler; boşsa kişi, kurum, yer ve tarih")


class Varlik(BaseModel):
    metin: str
    tur: str
    tur_tr: str
    bas: int
    son: int


durum = {}


def tanici_olustur():
    return VarlikTanici()


@asynccontextmanager
async def lifespan(app):
    durum["tanici"] = tanici_olustur()
    yield
    durum.clear()


app = FastAPI(title="Turkish NER and Anonymization", lifespan=lifespan)


@app.get("/turler")
def turler():
    return TURLER_TR


@app.post("/varliklar", response_model=list[Varlik])
def varliklar(istek: Metin):
    return durum["tanici"].varliklar(istek.metin)


@app.post("/anonimlestir")
def anonim(istek: AnonimIstek):
    secilen = KISISEL_TURLER
    if istek.turler:
        bilinmeyen = set(istek.turler) - set(TURLER_TR)
        if bilinmeyen:
            raise HTTPException(422, f"Bilinmeyen tür: {sorted(bilinmeyen)}")
        secilen = {t: KISISEL_TURLER.get(t, TURLER_TR[t].upper()) for t in istek.turler}
    v = durum["tanici"].varliklar(istek.metin)
    return {"anonim_metin": anonimlestir(istek.metin, v, secilen),
            "gizlenen": sum(x["tur"] in secilen for x in v), "varliklar": v}
