# Turkish Named Entity Recognition and Document Anonymization

**English** | [Türkçe](README.tr.md)

A model that finds 19 types of named entities in Turkish text, such as **person, organization, location, date, money and
title**, and an **anonymization** tool built on top of it: it replaces personal information in documents such as petitions,
contracts and complaint records with tags like `[KİŞİ-1]` (person) and `[KURUM-2]` (organization), in line with KVKK
(the Turkish personal data protection law).

```
Davacı Ayşe Demir, 12 Mart 2024 tarihinde Kızılay'daki Yıldız Market'ten aldığı ürünün bozuk çıktığını belirtmiştir.
Ayşe Demir, ürün için 1.250 TL ödediğini ve iade talebinin şirket müdürü Mehmet Kaya tarafından reddedildiğini ifade
etmiştir. Mehmet Kaya'ya 15 Mart 2024'te noter aracılığıyla ihtarname gönderilmiş, ancak Yıldız Market cevap vermemiştir.

↓

Davacı [KİŞİ-1], [TARİH-1] tarihinde [YER-1]'daki [KURUM-2]'ten aldığı ürünün bozuk çıktığını belirtmiştir.
[KİŞİ-1], ürün için 1.250 TL ödediğini ve iade talebinin şirket müdürü [KİŞİ-2] tarafından reddedildiğini ifade
etmiştir. [KİŞİ-2]'ya [TARİH-2]'te noter aracılığıyla ihtarname gönderilmiş, ancak [KURUM-2] cevap vermemiştir.
```

(A plaintiff states that a product bought from a store was faulty, the refund was refused by the store manager and a notice
was sent through a notary. Persons, dates, places and organizations are replaced.)

The same person gets the same number every time they appear, and Turkish suffixes are preserved ("Mehmet Kaya'ya" →
"[KİŞİ-2]'ya"), so the anonymized text stays readable. The example text is made up; the full version is in
[`ornekler/dilekce.txt`](ornekler/dilekce.txt).

I compared three approaches:

- Fine-tuning **BERTurk** (Turkish BERT)
- Fine-tuning **XLM-RoBERTa** (a model trained on 100 languages)
- **Qwen3 14B**, zero-shot: giving the sentence to a local LLM and asking for the entities as JSON

## Data

[Turkish WikiNER](https://huggingface.co/datasets/turkish-nlp-suite/turkish-wikiNER) (Turkish NLP Suite, CC BY-SA 4.0):
17,967 training, 1,000 validation and 1,000 test sentences from Wikipedia; the OntoNotes tag set plus title, 19 types.
Metric: entity-level F1 (`seqeval`), i.e. both the boundaries and the type of an entity must be correct.

## Results

| Model | Test F1 (1,000 sentences) | F1 on the same 300 sentences | Training | Speed |
| --- | --- | --- | --- | --- |
| **BERTurk** | **0.797** | **0.785** | 1.5 min | 0.3 ms/sentence (batched) |
| XLM-RoBERTa | 0.793 | 0.778 | 2.2 min | 0.3 ms/sentence |
| Qwen3 14B, zero-shot | | 0.435 | none | 2,662 ms/sentence |

Since the LLM is called separately for each sentence, it was measured only on the first 300 test sentences (13 minutes);
for a fair comparison, the other two models were also measured on the same 300 sentences. Times are on an RTX 5070 Ti.

![F1 by type](degerlendirme/grafikler/tur_f1.png)

### What I learned

- **The Turkish-specific model is only slightly ahead.** BERTurk is just 0.004 F1 better than XLM-R, which was trained on 100
  languages; but it is half the size (110 million parameters vs about 280 million for XLM-R) and trains faster. At this data
  size, the multilingual model also learns Turkish well.
- **Person is the easiest type** (F1 0.91): good news, since it is the most important type for anonymization. The hard types
  are title (0.56), law (0.43; only 6 in the test set) and time (0.22; 4 in the test set). Results for rare types are not reliable.
- **A small fine-tuned model is much better than a large zero-shot LLM** (0.785 vs 0.435) and hundreds of times faster.
  The LLM is reasonable on types such as person (0.67) and work of art (0.67), but very weak on cardinal numbers (0.13),
  dates (0.19), titles (0.08) and ordinals (0). For these types the boundaries depend on the dataset's annotation rules (e.g.
  which words of a date expression are part of the entity); the fine-tuned model learns these rules from the training data,
  while the LLM applies its own interpretation. Also, if the entity the LLM writes does not exactly match the words in the
  sentence (e.g. it drops a suffix), it counts as wrong; this metric is strict for the LLM.
- **Conclusion:** for a system that must follow a specific tag scheme and process many documents, a fine-tuned BERT; for a
  small number of varied requests with no fixed scheme, an LLM is a better fit.

## Anonymization

`src/varlik.py`:

- By default **person, organization, location and date** are hidden (types that can identify a person directly or
  indirectly); which types to hide can be chosen.
- The same entity gets the same number every time: the stem and suffix are separated, so "Ayşe Demir" and "Ayşe Demir'e"
  are the same person.
- A name the model misses stays unmasked; since F1 on the person type is 0.91, human review or additional rules (e.g. regular
  expressions for Turkish ID numbers and phone numbers) are recommended for sensitive documents.

## API and demo

The trained BERTurk model (421 MB) is under [Releases](../../releases); extract it to `models/berturk/`.

```bash
uvicorn api.app:app      # http://127.0.0.1:8000/docs
python demo.py           # http://127.0.0.1:7860
```

| Endpoint | Description |
| --- | --- |
| `POST /varliklar` | Entities in the text, their types and character positions |
| `POST /anonimlestir` | Anonymized text; types to hide can be chosen with `turler` |
| `GET /turler` | The 19 types and their Turkish names |

```json
{"metin": "Ayşe Demir İstanbul'da Mehmet Kaya ile görüştü."}
```

With Docker (with the model under `models/berturk/`):

```bash
docker build -t turkish-ner-anonymization .
docker run -p 8000:8000 turkish-ner-anonymization
```

## Running

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as s; s('turkish-nlp-suite/turkish-wikiNER', repo_type='dataset', local_dir='data/turkish-wikiNER'); s('dbmdz/bert-base-turkish-cased', local_dir='data/taban/bert-base-turkish-cased'); s('FacebookAI/xlm-roberta-base', local_dir='data/taban/xlm-roberta-base')"
python -m src.egit --taban data/taban/bert-base-turkish-cased --ad berturk
python -m src.egit --taban data/taban/xlm-roberta-base --ad xlm-roberta --ogrenme 3e-5
python -m src.llm_ner --adet 300           # requires qwen3:14b in Ollama
python -m src.grafikler
pytest
```

## Project structure

```
src/
  veri.py          WikiNER loading, type names
  egit.py          fine-tuning of BERT-based models and test report
  llm_ner.py       zero-shot with an LLM, conversion to BIO tags
  varlik.py        entity extraction from text, anonymization
  grafikler.py
api/app.py         FastAPI service
demo.py            Gradio interface
degerlendirme/     per-model results (precision, recall, F1 by type), figure
tests/             unit and API tests
```

## Limitations

- The data is Wikipedia; performance may differ on official correspondence, social media or spoken language. Legal documents
  would need additional fine-tuning on labeled data from that domain.
- The model does not recognize personal data such as Turkish ID numbers, phone numbers, e-mail addresses or IBANs (they are
  not in the dataset); a regular-expression-based layer should be added for them.

## References

- S. Schweter. *BERTurk: BERT models for Turkish.* 2020 (`dbmdz/bert-base-turkish-cased`, MIT).
- A. Conneau et al. *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020 (XLM-RoBERTa, MIT).
- D. Altinok. *A Diverse Set of Freely Available Linguistic Resources for Turkish.* ACL 2023 (Turkish NLP Suite).

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
