"""Tarayıcıda metin yapıştırıp varlıkları ve anonim halini görmek için arayüz.

Çalıştırma:  python demo.py   ->  http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr

from src.varlik import KISISEL_TURLER, VarlikTanici, anonimlestir

tanici = VarlikTanici()
ORNEK = (Path(__file__).parent / "ornekler" / "dilekce.txt").read_text(encoding="utf-8")


def calistir(metin, turler):
    v = tanici.varliklar(metin)
    vurgulu = [(metin[:v[0]["bas"]] if v else metin, None)]
    for i, x in enumerate(v):
        vurgulu.append((x["metin"], x["tur_tr"]))
        sonraki = v[i + 1]["bas"] if i + 1 < len(v) else len(metin)
        vurgulu.append((metin[x["son"]:sonraki], None))
    secilen = {t: KISISEL_TURLER[t] for t in turler}
    return vurgulu, anonimlestir(metin, v, secilen)


with gr.Blocks(title="Turkish NER and Anonymization") as arayuz:
    gr.Markdown("## Turkish NER and Anonymization\nMetindeki kişi, kurum, yer, tarih, para gibi varlıkları "
                "bulur; seçilen türleri KVKK'ya uygun şekilde gizler.")
    giris = gr.Textbox(ORNEK, lines=10, label="Metin")
    turler = gr.CheckboxGroup(list(KISISEL_TURLER), value=list(KISISEL_TURLER), label="Gizlenecek türler")
    dugme = gr.Button("Çalıştır", variant="primary")
    with gr.Row():
        vurgu = gr.HighlightedText(label="Bulunan varlıklar")
        anonim = gr.Textbox(label="Anonim metin", lines=10)
    dugme.click(calistir, [giris, turler], [vurgu, anonim])

if __name__ == "__main__":
    arayuz.launch()
