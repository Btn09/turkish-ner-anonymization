# Türkçe Varlık Tanıma ve Belge Anonimleştirme

[English](README.md) | **Türkçe**

Türkçe metinlerdeki **kişi, kurum, yer, tarih, para, unvan** gibi 19 tür adlandırılmış varlığı bulan bir model ve bunun
üzerine kurulu bir **anonimleştirme** aracı: dilekçe, sözleşme, şikâyet kaydı gibi belgelerdeki kişisel bilgileri
KVKK'ya uygun şekilde `[KİŞİ-1]`, `[KURUM-2]` gibi etiketlerle değiştiriyor.

```
Davacı Ayşe Demir, 12 Mart 2024 tarihinde Kızılay'daki Yıldız Market'ten aldığı ürünün bozuk çıktığını belirtmiştir.
Ayşe Demir, ürün için 1.250 TL ödediğini ve iade talebinin şirket müdürü Mehmet Kaya tarafından reddedildiğini ifade
etmiştir. Mehmet Kaya'ya 15 Mart 2024'te noter aracılığıyla ihtarname gönderilmiş, ancak Yıldız Market cevap vermemiştir.

↓

Davacı [KİŞİ-1], [TARİH-1] tarihinde [YER-1]'daki [KURUM-2]'ten aldığı ürünün bozuk çıktığını belirtmiştir.
[KİŞİ-1], ürün için 1.250 TL ödediğini ve iade talebinin şirket müdürü [KİŞİ-2] tarafından reddedildiğini ifade
etmiştir. [KİŞİ-2]'ya [TARİH-2]'te noter aracılığıyla ihtarname gönderilmiş, ancak [KURUM-2] cevap vermemiştir.
```

Aynı kişi metinde her geçtiğinde aynı numarayı alıyor ve Türkçe ekler korunuyor ("Mehmet Kaya'ya" → "[KİŞİ-2]'ya"),
böylece anonim metin hâlâ okunabiliyor. Örnek metin uydurma; tam hali [`ornekler/dilekce.txt`](ornekler/dilekce.txt).

Üç yaklaşımı karşılaştırdım:

- **BERTurk** (Türkçe BERT) ince ayarı
- **XLM-RoBERTa** (100 dilde eğitilmiş model) ince ayarı
- **Qwen3 14B**, sıfır eğitim: yerel LLM'e cümleyi verip varlıkları JSON olarak istemek

## Veri

[Turkish WikiNER](https://huggingface.co/datasets/turkish-nlp-suite/turkish-wikiNER) (Turkish NLP Suite, CC BY-SA 4.0):
Vikipedi'den 17.967 eğitim, 1.000 doğrulama, 1.000 test cümlesi; OntoNotes etiket seti artı unvan, 19 tür.
Ölçü: varlık düzeyinde F1 (`seqeval`), yani varlığın hem sınırı hem türü doğru olmalı.

## Sonuçlar

| Model | Test F1 (1.000 cümle) | Aynı 300 cümlede F1 | Eğitim | Hız |
| --- | --- | --- | --- | --- |
| **BERTurk** | **0,797** | **0,785** | 1,5 dk | 0,3 ms/cümle (grup halinde) |
| XLM-RoBERTa | 0,793 | 0,778 | 2,2 dk | 0,3 ms/cümle |
| Qwen3 14B, sıfır eğitim | | 0,435 | yok | 2.662 ms/cümle |

LLM her cümle için ayrı çağrıldığı için yalnızca ilk 300 test cümlesinde ölçüldü (13 dakika); adil karşılaştırma için
diğer iki model de aynı 300 cümlede ölçüldü. Süreler RTX 5070 Ti'de.

![tür bazında F1](degerlendirme/grafikler/tur_f1.png)

### Ne öğrendim

- **Türkçeye özel model çok az önde.** BERTurk, 100 dilde eğitilmiş XLM-R'den yalnızca 0,004 F1 iyi; ama yarı boyutta
  (110 milyon parametre, XLM-R yaklaşık 280 milyon) ve daha hızlı eğitiliyor. Bu veri boyutunda çok dilli model de Türkçeyi iyi
  öğreniyor.
- **Kişi en kolay tür** (F1 0,91): anonimleştirmede en önemli tür olduğu için iyi bir haber. Zor türler unvan (0,56),
  kanun (0,43; testte yalnızca 6 tane) ve saat (0,22; 4 tane). Az örnekli türlerde sonuç güvenilir değil.
- **İnce ayarlı küçük model, sıfır eğitimli büyük LLM'den çok daha iyi** (0,785'e karşı 0,435) ve yüzlerce kat hızlı.
  LLM kişi (0,67) ve eser (0,67) gibi türlerde makul, ama sayı (0,13), tarih (0,19), unvan (0,08) ve sırada (0) çok
  zayıf. Bu türlerde sınırlar veri setinin etiketleme kurallarına bağlı (ör. bir tarih ifadesinin hangi kelimelerinin
  varlığa dahil edildiği); ince ayarlı model bu kuralları eğitim verisinden öğreniyor, LLM ise kendi yorumunu yapıyor. Ayrıca LLM'in yazdığı varlık cümledeki
  kelimelerle birebir eşleşmezse (ör. eki atlanırsa) yanlış sayılıyor; bu ölçü LLM için katı.
- **Sonuç:** Belli bir etiket şemasına uyması gereken, çok sayıda belge işleyen bir sistemde ince ayarlı BERT; şeması
  belli olmayan, az sayıda ve değişken istek için LLM daha uygun.

## Anonimleştirme

`src/varlik.py`:

- Varsayılan olarak **kişi, kurum, yer ve tarih** gizleniyor (kişiyi doğrudan ya da dolaylı tanımlayabilecek türler);
  hangi türlerin gizleneceği seçilebiliyor.
- Aynı varlık her geçtiğinde aynı numara: kök ve ek ayrılıyor, "Ayşe Demir" ve "Ayşe Demir'e" aynı kişi.
- Eksik bulunan bir isim maskelenmeden kalır; kişi türünde F1 0,91 olduğu için hassas belgelerde insan kontrolü
  ya da ek kurallar (ör. TC kimlik no, telefon için düzenli ifadeler) önerilir.

## API ve demo

Eğitilmiş BERTurk modeli (421 MB) [Releases](../../releases) altında; `models/berturk/` klasörüne açın.

```bash
uvicorn api.app:app      # http://127.0.0.1:8000/docs
python demo.py           # http://127.0.0.1:7860
```

| Uç nokta | Açıklama |
| --- | --- |
| `POST /varliklar` | Metindeki varlıklar, türleri ve karakter konumları |
| `POST /anonimlestir` | Anonim metin; `turler` ile gizlenecek türler seçilebilir |
| `GET /turler` | 19 tür ve Türkçe adları |

```json
{"metin": "Ayşe Demir İstanbul'da Mehmet Kaya ile görüştü."}
```

Docker ile (model `models/berturk/` altındayken):

```bash
docker build -t turkish-ner-anonymization .
docker run -p 8000:8000 turkish-ner-anonymization
```

## Çalıştırma

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as s; s('turkish-nlp-suite/turkish-wikiNER', repo_type='dataset', local_dir='data/turkish-wikiNER'); s('dbmdz/bert-base-turkish-cased', local_dir='data/taban/bert-base-turkish-cased'); s('FacebookAI/xlm-roberta-base', local_dir='data/taban/xlm-roberta-base')"
python -m src.egit --taban data/taban/bert-base-turkish-cased --ad berturk
python -m src.egit --taban data/taban/xlm-roberta-base --ad xlm-roberta --ogrenme 3e-5
python -m src.llm_ner --adet 300           # Ollama'da qwen3:14b gerekli
python -m src.grafikler
pytest
```

## Klasör yapısı

```
src/
  veri.py          WikiNER okuma, tür adları
  egit.py          BERT tabanlı modellerin ince ayarı ve test raporu
  llm_ner.py       LLM ile sıfır eğitim, BIO etiketlerine çevirme
  varlik.py        metinden varlık çıkarma, anonimleştirme
  grafikler.py
api/app.py         FastAPI servisi
demo.py            Gradio arayüzü
degerlendirme/     model bazında sonuçlar (tür bazında kesinlik, duyarlılık, F1), grafik
tests/             birim ve API testleri
```

## Sınırlamalar

- Veri Vikipedi; resmî yazışma, sosyal medya ya da konuşma dilinde başarı farklı olabilir. Hukuk belgeleri için o
  alandan etiketli veriyle ek ince ayar gerekir.
- Model TC kimlik numarası, telefon, e-posta, IBAN gibi kişisel verileri tanımıyor (veri setinde yok); bunlar için
  düzenli ifade tabanlı bir katman eklenmeli.

## Kaynaklar

- S. Schweter. *BERTurk: BERT models for Turkish.* 2020 (`dbmdz/bert-base-turkish-cased`, MIT).
- A. Conneau ve ark. *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020 (XLM-RoBERTa, MIT).
- D. Altinok. *A Diverse Set of Freely Available Linguistic Resources for Turkish.* ACL 2023 (Turkish NLP Suite).

## Yazar

Batın Dikilitaş, Kocaeli Üniversitesi Yapay Zeka ve Makine Öğrenmesi
