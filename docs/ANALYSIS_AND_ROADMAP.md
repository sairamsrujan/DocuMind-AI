# DocuMind AI: analysis and roadmap

Written 26 December 2026, after reading all the project code, the docs, the college paper and report, and running tests on the saved model.

> Doing the quiz? Try [QUIZ.md](QUIZ.md) first. This file gives away several answers.

## 1. What the product is

DocuMind AI reads a document, works out what type it is, pulls out key details, and answers questions about it. Everything runs on your own computer, so private documents are not sent to a cloud service.

## 2. How it works

| Step | File | What happens |
|---|---|---|
| 1. Read | `pipeline/parser.py` | Gets text out of PDF, DOCX, EML and images. Images go through Tesseract OCR. Small ones are enlarged first, and sideways pages are turned upright. |
| 2. Classify | `pipeline/classifier.py` | A fine-tuned RoBERTa model reads the first 512 tokens, and later parts of long documents. On old black and white scans, a small picture model (`pipeline/look.py`) also looks at the page. Together they pick one of 15 types with a confidence score. |
| 3. Extract | `pipeline/extractor.py`, `pipeline/invoice.py`, `pipeline/budget.py`, `pipeline/page.py`, `pipeline/mac_reader.py`, `pipeline/dates.py`, `pipeline/items.py`, `pipeline/india.py` | Regex patterns find dates, amounts, emails and phones, plus extra fields for invoice, budget, email, resume, letter and memo. Totals and items are checked by adding up. |
| 4. Ask | `pipeline/rag.py`, `pipeline/library.py` for a whole folder | Splits text into 500-character chunks, turns them into vectors, finds the 3 that fit the question best by meaning and by exact words, and asks a local LLM to answer from them. |

Three ways to use it: the Streamlit website (`app/app.py`), the terminal menu (`main.py`) and the REST API (`api/api.py`). All three call the same `pipeline/` code.

`train/train_classifier.py` made the first text models by fine-tuning `roberta-base` on OCR text. The one in use was then trained on modern documents too (`train/train_modern.py`). `train/train_look.py` made the picture model from up to 2,500 pages per type.

## 3. Tech stack

| Job | Tool |
|---|---|
| Classification | PyTorch, Hugging Face Transformers, `roberta-base`, `dinov2-small` |
| OCR | Tesseract through pytesseract, and the text reader of macOS on a Mac |
| File reading | pypdf, python-docx, Python `email` |
| Extraction | Python `re` (no machine learning) |
| Embeddings | `all-MiniLM-L6-v2` (384 numbers per chunk) |
| Search | FAISS `IndexFlatIP` for the meaning, plus exact words (BM25) |
| Answering | Qwen2 1.5B through Ollama, or Qwen2.5 7B with 16 GB of memory. Qwen3-VL 4B for totals that are hard to read |
| Interfaces | Streamlit, FastAPI, colorama and tabulate |
| Data | 40,952 images from RVL-CDIP and Tobacco3482 |

## 4. Measured results

### Classification

| Test | Accuracy |
|---|---|
| **Locked exam of real modern pages: 501 unseen pages of 12 types (with SigLIP 2, 31 December 2026, in use now)** | **96.6%** (95% range: 95% to 99%) |
| **Locked test set of old scans with corrected labels: 1,342 unseen images of 15 types (with SigLIP 2, 31 December 2026, in use now)** | **93.7%** (95% range: 92% to 95%) |
| Same models, all 1,445 images with the original labels | 87.1% (95% range: 85% to 89%) |
| Without SigLIP 2: modern pages, old scans with corrected labels, old scans with the original ones | 94.1%, 92.4%, 85.9% |
| Models of 29 December 2026, real modern pages | 94.2% (95% range: 92% to 97%) |
| Models of 29 December 2026, old scans with the original labels (90.7% with the corrected ones) | 89.1% (95% range: 87% to 91%) |
| Same test set, first and third text model with the look (28 December 2026) | 89.9% (95% range: 88% to 91%) |
| Same test set, first and third model together, words only (28 December 2026) | 82.2% (95% range: 80% to 84%) |
| Same test set, first and second model together (27 December 2026) | 77.9% (95% range: 76% to 80%) |
| Same test set, first model alone | 72.4% (95% range: 70% to 75%) |
| First quick check of the first model: 600 images outside the training pool | 70.7% (95% range: 67% to 74%) |
| First model, the 150 images used by the evaluation notebook | 82.7% |
| First model, the 45 sample PDFs in `tests/test_samples` | 75.6% (34 of 45) |
| First and second model together, same 45 PDFs | 77.8% (35 of 45) |
| First and third model together, same 45 PDFs | 73.3% (33 of 45) |
| First model, same 45 PDFs with the title line removed | 62.2% (28 of 45) |

How the 600-image check was done: I rebuilt the training script's pool (seed 42, 200 per type), excluded it, and sampled 40 other images per type. If the original training run used a different sample, a few of these images may have been seen in training. That would make the true figure slightly lower, not higher.

**About earlier accuracy figures**

Earlier documents for this project quote figures from 76% up to 95.6%. Some of them came from small tests of 30 to 45 documents, run at different times, so they can't be compared with each other or with the result above.

The project now uses two figures: **96.6%** on real modern pages and **93.7%** on old scans with corrected labels, both on locked test sets. Those pages are never used for training, and anyone with the two datasets can repeat the tests with one command each.

**What looking at the page added (28 December 2026)**

Until now, the models only knew the words. But people recognise an advert or a handwritten note at a glance. So a small picture model (DINOv2-small, 44 MB, free licence) learned from 33,706 training pages how each type *looks* (`train/train_look.py`, about 2 hours and 20 minutes on the Mac). For scans and photos, the app now combines what the words say and what the page looks like (`pipeline/look.py`).

| | Practice set (1,420) | Final test (1,445) | Asks the user | Right when it does not ask |
|---|---|---|---|---|
| Words only (first and third model) | 80.1% | 82.2% | 41% | 95.5% |
| Look only | 84.2% | not run | | |
| **Words and look** | **88.1%** | **89.9%** | **25%** | **97.0%** |

- **It is the biggest step so far, and the app asks less often.** The two weights that combine words and look were chosen so that "90% sure" really means right 9 times out of 10. They were tuned on the practice set, so trust the final test.
- Pages with almost no readable text gain most. In a first check after one round of training, the type of pages with fewer than 11 letters was right for 72% by their look, and for 26% by their words. In a folder, such pages now get a type too, marked "please check".
- **It does not cheat with the scanner.** All `Report` images come from another, sharper source, so every page is first made equally sharp. Of 116 sharp pages of other types, the look alone called at most 1 a report.
- A second look at larger or zoomed pages was tried and dropped. It changed the practice score by less than a point.
- Near-copies don't explain the gain: without the 49 practice pages that look most like a training page, the result was the same.
- **This score is for old black and white scans.** The model has never seen a modern page. As a test, 45 modern sample files were turned into clean pictures, made-up grey scans and made-up photos. By their look alone, only 3 to 6 of 45 were right, and some wrong answers were very sure. Mixed with the words, the result fell from 34 of 45 to 24 for the grey scans and 27 for the clean pictures.
- **So the app first checks if it knows this kind of page** (`is_familiar` in `pipeline/look.py`): pure black and white, no colour, an even white, and at least a speck of dust. If not, the words decide alone, and modern pages get the same 34 of 45 as before. This costs about 0.5 points on the old practice pages. The 45 samples all have the same plain layout, which is hard for a model that looks at pages, so real modern documents may do better.
- **What this means: for modern documents nothing has changed yet.** Modern pages with known types, to learn from and to test with, are now the most important thing that is missing.
- Digital PDFs, Word files and emails have no picture. There, the two text models decide alone, as before.
- Light mode: with only the first text model and the look, a check on the practice set after two rounds of training gave 86.0%, against 87.7% with both text models, for 0.4 GB less memory.
- Looking at a page takes about 0.1 seconds.

**Real modern pages (29 December 2026)**

RVL-CDIP-N is a public set of 1,002 pages, mostly from the years after 2000, collected by Larson and others and already sorted into 12 of our 15 types (licence CC BY 3.0). It has no reports, slides or advertisements. `evaluation/public_splits.csv` divides it once and for all: 501 pages are a locked exam, 249 are for comparing ideas, and 252 may be learned from. Pages that look or read alike are always in the same part.

| Setup | Check pages (249) | Locked exam (501) | Asks the user (exam) | Right when it does not ask (exam) |
|---|---|---|---|---|
| Before learning anything modern | 88.2% | 91.8% ± 2.7% | 34% | 99.4% |
| **With the model that also learned modern documents** | **95.0%** | **94.2%** ± 2.5% | **16%** | 98.1% |

- Real pages turned out easier than the made-up files below. Those were meant to be hard.
- The weakest types on the exam are forms (86%), memos (87%) and emails (88%, only 17 pages).

**One model for old and modern documents (29 December 2026)**

`train/train_modern.py` went on from the third model for three rounds, about 75 minutes on the Mac. In each round it saw up to 200 old scans of each type, the real modern pages marked "learn", and 210 practice documents, the last two four times each. The practice documents (`train/make_modern.py`) were written by Qwen2.5 7B on this Mac, with invented people. They are changed every time they are shown: with a title page, a certificate or a table of contents in front, from a later page on, or with the mistakes of a badly read photo.

| The text model alone, without the look of the page | Before | After |
|---|---|---|
| Real modern pages, check part | 89.9% | 94.5% |
| Practice documents of kinds it has not seen | 59.1% | 81.1% |
| Old scans, practice set | 80.5% | 81.3% |

Together with the look, this one model turned out as good as all three text models. So the app now uses **one text model instead of two**. That saves about 0.5 GB of memory and disk, and light mode sorts as well as better mode.

| The whole app | Before | Now | Asks the user | Right when it does not ask |
|---|---|---|---|---|
| Real modern pages, locked exam (501) | 91.8% | **94.2%** | 16% | 98.1% |
| Old scans, locked test (1,445) | 89.9% | 89.1% ± 1.7% | 25% | 96.4% |
| Private folder of modern files (79) | 61 right | **71 right** | 20% | 95.2% |

- The four real files from the college project are now all right (0 before). They begin with a title page. That problem was found with these same files, so this is not a fully fair test. The practice documents were made without copying anything from them.
- The app asks much less often about modern documents, and is wrong slightly more often when it does not ask (98.1%, 99.4% before).
- In the private folder it was sure but wrong 3 times: a handwritten thank-you letter, slides of a start-up, and a data sheet for concrete.

**Corrected labels (31 December 2026)**

About one in ten labels of RVL-CDIP is wrong. Larson and Leach checked them by hand and published the corrections (2026, licence CC BY 4.0). `evaluation/label_fixes.csv` lists the 4,583 of our pages that change: 1,049 get another type, and the rest have no single clear type and are left out. Budgets and invoices were mixed up most often. The images and the locked lists stay as they are, so every old scan score now comes twice: with the old and with the right labels.

Both models were then trained again with the right labels: the look from the start (4 rounds), the text model for 3 more rounds. The rule was fixed before the exam: the app only changes if the new pair is better on the modern exam and not worse on old scans.

| Whole app, locked pages | Models of 29 December | Trained on right labels | Pages better / worse |
|---|---|---|---|
| Real modern pages (501) | **94.2%** ± 2.5% | 94.1% ± 2.5% | 3 / 4 |
| ... asks the user | 15.6% | **9.4%** | |
| ... right when it does not ask | **98.1%** (8 wrong) | 97.6% (11 wrong) | |
| Old scans, right labels (1,342) | 90.7% ± 1.6% | **92.4%** ± 1.5% | 49 / 28 |
| ... asks the user | 22.1% | **16.2%** | |
| ... right when it does not ask | 96.9% | **97.9%** | |
| Old scans, old labels (1,445) | **89.1%** ± 1.7% | 85.9% ± 1.8% | 26 / 77 |
| Private folder of modern files (79) | **71 right**, 3 sure but wrong | 70 right, 1 sure but wrong | 1 / 2 |
| Sample PDFs in `tests/test_samples` (45) | 40 right, 2 sure but wrong | **43 right**, 0 sure but wrong | |

- **By that rule, the new pair did not win.** On modern pages the two pairs are equally good. The app was switched to it anyway, on 31 December 2026, as a decision made after seeing the scores: the rule had not considered how often the app asks, and the new pair asks much less at the same accuracy. So read it as "as accurate on modern pages, and fewer questions", not as more accurate.
- The new pair is better on old scans (a difference this large would be chance about 1 time in 45), and it asks less often everywhere. On modern pages it is also sure but wrong slightly more often.
- It looks worse with the old labels because it no longer copies their mistakes, such as invoices filed under `budget`.
- On the practice pages the new pair was slightly behind on modern pages (92.6% against 95.0%, 1 better and 6 worse of 249). Averaging the weights of the old and new models gave no clear gain either.
- The study behind the corrections found a much larger gain on modern pages, but for models that had never learned from modern pages. Ours had already learned from 252.

**Better eyes: SigLIP 2 (31 December 2026)**

SigLIP 2 is a picture model by Google (`google/siglip2-base-patch16-512`, licence Apache 2.0). Only its picture half is needed: 374 MB as it comes, 187 MB as it is stored here. It stays as it is. A single small layer on top learned our types from 7,200 old scans with corrected labels and the 252 modern "learn" pages, each counted ten times. Its scores are then mixed with those of the whole app, with two weights chosen on the practice pages.

| | Without SigLIP 2 | With SigLIP 2 | Pages better / worse |
|---|---|---|---|
| Modern practice pages (249) | 92.6% | 96.4% | 8 / 0 |
| Old practice scans, right labels (1,300) | 92.1% | 93.8% | 28 / 12 |
| **Real modern pages, locked exam (501)** | 94.1% ± 2.5% | **96.6%** ± 2.0% | 14 / 0 |
| ... asks the user | 9.4% | **5.8%** | |
| ... right when it does not ask | 97.6% (11 wrong) | **99.6%** (2 wrong) | |
| **Old scans, right labels, locked test (1,342)** | 92.4% ± 1.5% | **93.7%** ± 1.4% | 32 / 14 |
| ... asks the user | 16.2% | 16.5% | |
| ... right when it does not ask | 97.9% (24 wrong) | **99.0%** (11 wrong) | |
| Old scans, old labels (1,445) | 85.9% | 87.1% | 38 / 20 |
| Private folder of modern files (79), after building it in | 70 right | **73 right** | 3 / 0 |

- The setup and the rule were fixed before the exam, and it was scored once, before it was built into the app (`pipeline/siglip.py`). The app then gave the same type on all 683 practice pages compared, so the scores hold for it too.
- **What it costs**, measured on an Apple M4: 0.33 seconds to sort a page instead of 0.11, one more second to start, and 0.55 GB more memory (1.2 GB for all sorting models). With 2 processor cores, a page takes about 0.4 seconds. Reading the text of a scan takes longer, about 1.5 seconds. Leaving `siglip_path` empty in `config.yaml` turns it off.
- **The modern example pages matter.** SigLIP alone, taught only with old scans, got 224 of 249 modern practice pages (with 1,920 scans), and about 244 with the 252 modern pages added. They come from the same collection as the exam, so other modern documents may gain less.
- **Photos:** the modern practice pages were turned into made-up phone photos (tilted, shadow, blur, dark table) and grey scans. Compared with the words alone, SigLIP still made 10 and 12 pages better and none worse. The words were read from the clean pages, so real photos will be harder.
- It needs a picture of the page. Digital PDFs, Word files and emails have none, so nothing changes for them.
- **Drawing the first page of digital PDFs was tested and dropped.** With macOS's own preview tool and the same weights, the 45 sample PDFs went from 43 right to 40, and the 34 digital PDFs of the private folder from 31 to 30. The app also asked more often (17 instead of 8, and 9 instead of 6). The words of a digital PDF are exact, so the picture adds little. Nearly all of these files are made up, and the samples share one plain layout, so it is worth another test once there are real PDFs with known types. The tool for it would be pypdfium2 (about 4 MB, BSD and Apache 2.0). PyMuPDF is no choice, because of its AGPL licence.
- Not tested: real phone photos, and Hindi and Telugu pages, where it is not used. Speed and memory were not measured on an 8 GB computer.

**Learning from the user (31 December 2026)**

`pipeline/learning.py` remembers documents that the user corrected, as numbers from the small search model (text) and from SigLIP (first page). Neither was trained on our types. To test it, one of the 15 types was hidden from the app and taught again with a few examples. These are practice pages. The locked exam was not used.

| Average of all 15 types, in the experiment | 5 examples | 10 | 20 | Other pages wrongly given the new type (20) |
|---|---|---|---|---|
| Scans, with text and picture | 53% found | 71% | 83% | 1.0% |
| Text only, like digital files | 44% | 64% | 76% | 3.0% |

- The finished module was checked with four of these types (invoice, resume, memo, questionnaire). With 20 examples it found 90% on scans and 86% with text only.
- By text alone, "sure" answers were right less than 90% of the time, so then the user is always asked, unless the document is nearly the same as a corrected one.
- **Corrections of built-in types only count for very similar documents.** At first they changed the whole type. The corrected pages were then right, but after 87 corrections all others fell from 94.0% to 85.5%, because corrected pages are unusual ones. With the limit there was no loss (94.0%).
- After one correction, the same page was right 40 of 40 times.
- The goal of the plan, 90% with 20 examples, was not reached on average. The hidden types are broad, and a user's own type may be easier, but that is not tested with real documents.
- Not possible yet: documents in Hindi, Telugu and other languages, and teaching from the terminal or the web service. What was learned is used everywhere.

**A second opinion on unsure pages (31 December 2026)**

The idea: when the app is unsure, a second model on the same computer guesses the type too, and if both agree, the user is not asked. In a first test with the older models, both agreed on 23 pages and all 23 were right. With the models in use now, it did not hold up. Of the practice pages, 197 are unsure (22 modern ones and 175 old scans):

| | Right of 197 | Agrees with the app | Right when both agree |
|---|---|---|---|
| The app alone | 126 | | |
| Qwen3-VL 4B, looking at the page | 99 | 82 | 67 (82%) |
| Qwen2.5 7B, reading the text | 66 | 59 | 47 (80%) |

- **So agreeing is not enough to stop asking.** One in five of those pages would be wrong without the user knowing. Models that ask less leave only the hard pages.
- Weighing the probabilities of both was tried too. It would save about one question in five, but only 84% of those answers were right, and the app promises at least 90%.
- On pages without help from the page-look model, Qwen3-VL was right more often (16 of 23, the app 9). But on the 10 modern ones, mixing the two gave no gain, and 23 pages are too few to build a rule on.
- **What was built instead is a hint.** The website offers "Take a second look" on an unsure scan (better mode, with Qwen3-VL installed, about 8 seconds). The user still decides. When the two models disagree, one of them was right on 91 of 115 pages, and on all 12 modern ones.
- The locked exam was not used for this.
- Measured again after SigLIP 2 was built in, on 171 unsure pages: the app was right on 113, Qwen3-VL on 79, and when both agreed on 58 of 74 (78%). So it stays a hint.

**Clues from the file itself (`pipeline/clues.py`).** A document of four or more pages is also read from about a third and two thirds on, and the opinions are averaged. A PDF whose pages are nearly all wide, with few words, is a set of slides. An `.eml` file is an email.

**Small pages are enlarged before they are read (29 December 2026)**

Pictures sent by phone, and about 85% of our old scans, are only about 1,000 pixels high. Tesseract is made for larger letters. On practice pages, enlarging them to 3,000 pixels gave over a third more real words. It takes about three times as long to read such a page. The type scores did not change much (old scans 88.1% to 88.0%, real modern pages 88.2% to 86.1%, a difference of five pages), but search and details have more text to work with.

**First test with modern documents (28 December 2026)**

79 modern files were sorted into folders and scored once with `python -m evaluation.evaluate_own`. 75 are made up: five for each type, with invented names and different layouts, as digital PDFs, Word files, an email, made-up scans and made-up phone photos. 4 are real files from the college project.

| Files | Right |
|---|---|
| **All** | **61 of 79 (77%)** |
| Digital PDF, Word and email (made up) | 36 of 43 |
| Scans (made up) | 13 of 15 |
| Phone photos (made up) | 12 of 17 |
| **Real files from the college project** | **0 of 4** |

- The app asked about 51% of the files. When it did not ask, it was right 97% of the time.
- All five notes were wrong. Data sheets and requirements (2 of 5) and slides (4 of 7) were weak too. Seven types had no mistake: emails, forms, news, resumes, budgets, invoices and questionnaires.
- The real files (a report, a paper and two sets of slides) were mostly taken for a resume, one of them with 92% confidence. All four are long and begin with the same kind of title page, with names and a college. The models only read the beginning. This is a guess and not tested yet.
- **How far to trust this:** I wrote the 75 files myself and knew how the app works, and each has only one page. Four real files from one project are very few. Real documents from many people are still needed.
- These files are now a test set. To improve the app, learn from other files, or the score means nothing.
- The files are in a private folder outside this project.

**What the third model added (28 December 2026)**

The third model learned from up to 1,000 images per type (13,776 in all), with sideways pages turned upright. It replaces the second one, so the app still uses two models and no more memory.

| Models together | Practice set (1,420) | Final test (1,445) | Asks the user | Right when it does not ask |
|---|---|---|---|---|
| First and second (before) | 77.9% | 77.9% | 43% | 94.6% |
| **First and third** | **80.1%** | **82.2%** | **41%** | **95.5%** |

- On the practice set, 68 pages became right and 31 became wrong. That is very unlikely to be luck (about 1 in 3,000).
- The 77.9% on the final test is from before sideways pages were turned upright, so a part of the gain on that test comes from that.
- On the final test, `Letter` went from 76 to 87 of 100 and `Note` from 64 to 70. `Report` stays the weakest: 30 of 45.
- The third model finished 4 of its 5 rounds. The Mac restarted during the last one, and the model of round 4 was used.
- The third model alone reached 78.5% on the practice set. All three together reached 78.6%, so a third one is not worth its memory.
- **Clean digital PDFs got slightly worse:** 33 of the 45 sample PDFs are right, down from 35. The app marked every one of the 12 wrong ones to be checked. More old scans don't teach the model about modern files.

**Long pages: tried and dropped.** The models read the first 512 tokens, and 385 of the 1,420 practice pages are longer. Reading all of a page in parts and averaging was worse, for one model and for every pair (80.1% fell to 78.9%). The top of a page says most about its type.

**What the second model added (27 December 2026)**

| Model | Practice set (1,420) | Final test (1,445) | Asks the user | Right when it does not ask |
|---|---|---|---|---|
| First, up to 200 images per type | 73.3% | 72.4% | 49% | 93.6% |
| Second, up to 500 images per type | 75.5% | not run | 26% (practice set) | 89.4% (practice set) |
| **Both, scores averaged** | **77.4%** | **77.9%** | **43%** | **94.6%** |

- The second model alone was better on average but caught fewer reports (13 of 20, down from 18). Reports have only 200 training images against 500 for the others. Averaging brought that back to 16 of 20.
- On the final test, 12 types improved and `questionnaire` stayed at 81%. Two dropped slightly: `Resume` from 98 to 97 of 100, and `Report` from 34 to 31 of 45. The biggest gains were `Note` (50% to 64%), `Letter` (65% to 76%), `budget`, `News` and `invoice` (10 points each).
- The cost is about 0.1 seconds more per document on an Apple M4, and 0.4 GB more memory. Set `second_classifier_path` to `""` in `config.yaml` to use one model.

**Accuracy by type on the 600 unseen images (first model):**

| Strong | Middle | Weak |
|---|---|---|
| Resume 93%, Email 88%, specification 85%, Report 82% | Memo 78%, questionnaire 75%, Scientific 72%, advertisement 72%, News 68%, invoice 68% | Form 62%, Note 57%, budget 57%, Letter 53%, presentation 50% |

- Pages with little text are the main problem: 49% correct below 200 characters, 76% above.
- Confidence is useful. When the model is at least 90% sure (51% of documents), it is right 94.7% of the time.

### Sideways pages

About 1 in 10 practice images (157 of 1,420) was scanned sideways or upside down. Tesseract reads most of those as nonsense, so the type was right for only 52% of them, against 80% for upright pages.

The app now looks at how many words were read clearly. If there are fewer than 10, or fewer than 15% of all words, it also reads the page turned each way and keeps the clearest reading (`read_upright` in `pipeline/parser.py`). This works the same on every computer. Photos from a phone are turned the way the phone was held.

| Practice set, both models | Before | After |
|---|---|---|
| All 1,420 images | 77.4% | **77.9%** |
| The 101 pages the app turned | 64 right | **71 right** |
| Clear words on those pages (middle value) | 1 | **19** |
| Asks the user | 44% | 42% |
| Right when it does not ask | 94.3% | 94.2% |

- The gain in type accuracy is small enough to be chance. The sure gain is the text: pages that gave nonsense can now be read.
- Retraining may add more. Both models learned from the nonsense text, where nonsense often meant `presentation`. So among the turned pages, presentations fell from 22 to 18 right of 30, while all other types rose from 42 to 53 of 71. The next model is trained on upright text.
- Asking Tesseract for the direction was tried first. On these old scans it was often wrong.
- About 1 in 4 of these old scans gets the extra look, which takes about half a second more. Clear pages take the same time as before.
- Not solved: about 60 of the sideways pages stay as they were. They are mostly adverts and pictures with few words, faint tables and handwriting.

### Reading scanned invoices

The app reads a scanned invoice again to find its number and total (`pipeline/invoice.py`). It uses where each word sits on the page, turns sideways pages, and compares several readings of each value. If they disagree, that reading is not used.

- **On a Mac:** the text reader built into macOS reads the page first (`pipeline/mac_reader.py`). Tesseract then looks for anything still missing. Nothing extra has to be installed, and it works offline.
- **On other computers:** Tesseract does all of it. Set `DOCUMIND_NO_MAC_READER=1` to get the same on a Mac.

I read 190 old scanned invoices by eye and saved the correct answers in `evaluation/invoices.csv`. The rules were built on 150 of them. The other 40 were scored once, when the rules were nearly finished.

| Found correctly | Before | Tesseract | Mac reader |
|---|---|---|---|
| **40 unseen invoices: totals** | 3 of 27 | **12 of 27** | **14 of 27** |
| **40 unseen invoices: invoice numbers** | 0 of 17 | **6 of 17** | **5 of 17** |
| 40 unseen invoices: wrong answers | 0 | 2 | 4 |
| 150 practice invoices: totals | 11 of 111 | 57 of 111 | 77 of 111 |
| 150 practice invoices: invoice numbers | 12 of 69 | 29 of 69 | 47 of 69 |

- Trust the unseen rows. The practice rows are higher because the rules were adjusted on those pages.
- On the unseen pages the two readers did about equally well. Most of the gain came from better rules, which every computer gets. With 40 pages, a difference this small could be chance.
- After the unseen test, three things were added: Tesseract as the backup on a Mac, a fix for stray letters the Mac reader puts after numbers, and support for small tables headed "Invoice". The Mac practice figures include them. The unseen figures do not.
- These are hard pages: faint, handwritten on, sideways, and some in Dutch, French or German. PDFs that already contain text are read as before.
- It takes about 0.5 to 1.8 seconds per page on an Apple M4. The very first read on this Mac took 26 seconds, while macOS prepared its reader.
- When the Mac is short of memory and several programs use its reader at once, macOS can refuse a page. It then refuses every page from that program. So the app starts a new small program for the reader, which takes about a quarter of a second per read. If that fails too, Tesseract is used.
- 97 of these 190 pages come from the locked classification test set. They are used only to check invoice reading, never to train a classifier.

**Checking the total by adding up**

The app now also adds up the amounts on an invoice, for scans and for digital files:

- If they give the total, it says so.
- If the subtotal and the lines after it give something else, it warns the user. This also catches invoices that are simply wrong, such as 1,000 + 180 = 1,280.
- A total that was hard to read is accepted if the amounts prove it.
- If more is added after the total, as in "Total 411.65, charge 8.23, to pay 419.88", the last sum is used.

I picked 40 new invoices at random and read their totals by eye. The same readings were scored with and without the check.

| Totals found correctly | Without the check | With the check |
|---|---|---|
| **40 unseen invoices, Mac reader, as first scored** | 20 of 31 | **20 of 31** |
| The same, after one fix | 20 of 31 | 21 of 31 |
| 40 unseen invoices, Tesseract | 12 of 31 | **13 of 31** |
| 190 practice invoices, Mac reader | 93 of 138 | 98 of 138 |
| 190 practice invoices, Tesseract | 66 of 138 | 67 of 138 |

- On the unseen invoices, the first version found one total more and spoiled one that was right: a single odd reading and a stray "7" happened to add up. That was fixed, but the fix has had no unseen test of its own.
- "Adds up" is the main gain. With the Mac reader it appeared on 39 of the 230 invoices, and the total was right on 38 of them.
- The warning is rare on scans: 1 of the 230 invoices, and that total was really wrong.
- Most scanned invoices can't be checked, because they have one line only or some amounts are hard to read. The app then says nothing.
- Letting any two amounts on the page prove the total was tried and dropped. It checked only 3 more invoices, and would have "proven" 4 to 7 of every 100 slightly wrong totals.

**A model that can see, for totals nobody else found (29 December 2026)**

In better mode, `pipeline/vision.py` asks Qwen3-VL 4B (Apache 2.0, runs in Ollama) for a total that is still missing. It was tried on the practice invoices where the app had found no total:

| Its total is also in Tesseract's text | Right | Wrong or made up |
|---|---|---|
| Yes | **8** | **0** |
| No | 13 | 8 |

- **On the 40 newest pages, which it was never tuned on, it helped less.** The totals found stayed at 21 of 31. It added 7 suggestions marked "please check", and 4 of them were right. None of its mistakes was shown as certain.
- So a total is only used without a warning if the text has it too. Any other total is shown with "please check".
- For invoice numbers it was wrong more often than right, so it is not asked for them.
- It takes about 11 seconds a page, and only for pages without a total.
- Ollama keeps every picture it was shown, and had filled 8 GB of memory after about 70 pages. So the app unloads the model after every 12 pages.

Repeat it with `python -m evaluation.evaluate_invoices`. Add `--split final` for the 40 newest pages, or `--tesseract` for what other computers get.

### Reading budgets

The app turns a budget into a table (`pipeline/budget.py`): the period it covers, a note such as "in thousands", the column names, every item, and the final total. It works for scans, PDFs and Word files. It understands 1,250,000 and the Indian 12,50,000, and shows amounts the way the document does.

A scan is read three times. An amount counts as sure if the amounts around it add up, or if all three readings agree. Every other amount gets a "?", so the user knows to check it.

I read 180 old scans from the `budget` folder by eye and saved the correct answers in `evaluation/budgets.csv`. Before this, the app read nothing special from a budget.

| 40 unseen pages, scored once | Mac reader | Tesseract |
|---|---|---|
| **Final total row, every amount right and sure** | **8 of 14** | **7 of 14** |
| Period | 22 of 24 | 18 of 24 |
| Pages without a final total, left empty | 15 of 17 | 16 of 17 |
| Amounts marked as sure that were misread | 0 | 0 |

- This was the second fair test. The first one, on 40 other pages, gave only 8 of 22 totals with the Mac reader and 4 of 22 with Tesseract. It showed three real faults: the Mac reader sometimes drops the last digit, totals with other names ("Amount due", "Investment") were not known, and neither were totals of two subtotals plus a loose item. They were fixed, and 40 new pages were picked at random for the second test.
- 14 totals is a small number, so 8 of 14 could easily have been 6 or 10.
- On the other 140 pages, which the rules were adjusted on, it is 44 of 69 totals with the Mac reader and 31 of 69 with Tesseract. Trust the unseen scores.
- The totals wrongly given on pages without one (2 with the Mac reader, 1 with Tesseract) were real amounts from the page, but subtotals. The final total was on the next page.
- After the second test, a few small things changed: a "Grand total" that goes on on the next page is left empty, a date stamp is no longer taken as the period, and columns are named and lined up better. The scores above do not include them.
- On two full tables from the unseen pages, all 120 amounts shown were right. Two short rows were missing.
- "Adds up" is strong proof that the digits are right, but it does not prove that the row is the final total. On 7 of 9 unseen pages it was. The other two are the subtotals above.
- Many pages in this folder are not budgets at all, but cheques, bills, forms and cover pages.
- Not solved: handwriting, very small or faint print, and tables that go on over several pages. Column names on old scans can have wrong letters.
- It takes about 1 to 2 seconds per scanned page on an Apple M4.
- 100 of the 180 pages come from the validation set and 40 from the locked classification test set. They are used only to check budget reading, never to train a classifier.

Repeat it with `python -m evaluation.evaluate_budgets`. Add `--split final` for the 40 pages of the second test, or `--tesseract` for what other computers get.

### Question answering

Small test: all 45 sample PDFs joined into one long document, 16 questions with known answers and 4 with no answer.

| Measure | Result |
|---|---|
| Right chunk in the top 3 | 14 of 16 |
| Correct answer, Qwen2 1.5B (current) | 12 of 16 |
| Correct answer, Qwen2.5 3B | 13 of 16 |
| Correctly said "cannot find" | 4 of 4 for both |
| Right chunk ranked first, current search | 11 of 16 |
| Right chunk ranked first, with a reranker added | 14 of 16 |

The bigger LLM helped less than better search did.

**Better search (28 December 2026).** The search now compares the meaning and also looks for the exact words (BM25), because names, codes and amounts have little meaning on their own. It needs no extra model. I wrote 100 questions about the same 45 sample PDFs (`evaluation/questions.csv`). Half were used while working, and the other half, about other documents, were scored once:

| 50 unseen questions | Meaning only (before) | Meaning and words (now) |
|---|---|---|
| Right passage first | 36 | **39** |
| Right passage in the top 3 | 45 | **49** |

- On the 50 practice questions, the top 3 went from 40 to 47.
- Giving a passage some credit for its neighbours was tried and dropped. It helped with one passage size and hurt with another.
- Later the same day, the way words are counted was made fairer: as a share of the whole question. The unseen half then gave 40 first and 49 in the top 3, so it is no worse. It matters most for Hindi, below.
- **Answers of the language model** (Qwen2 1.5B, the current one): 45 of the 50 unseen questions right, and it said "cannot find" for all 5 questions without an answer. On the practice half it was 44 of 50, and 4 of 5.
- The model now answers without randomness, so the same question always gets the same answer. A longer, clearer instruction was tried and dropped: practice fell from 44 to 39.
- All 45 documents are joined for this test, so the model can mix up similar ones, such as two invoices. With one document at a time this happens less.
- These sample documents are short and clean. Long, scanned documents will be harder.
- In a PDF with several pages, every source now says which page it is from.

Repeat it with `python -m evaluation.evaluate_search`. Add `--split final` for the unseen half, or `--answers` to score the language model too.

### The items of an invoice

The app now also lists what was bought: each item with its quantity, price and amount (`pipeline/items.py`). Reading a table from a scan goes wrong easily, so there is one rule: **the items are only shown if they add up** to the subtotal or the total. A quantity and a price are only shown if they multiply to the amount.

- The 3 digital sample invoices are read completely, with 10 of 10 items right.
- Old scans rarely give a full list. In a small look at 16 practice invoices, 3 had items that add up. Many of the others have only one item, or a table that is hard to read. How often the names of the items are right was not measured.

### Really offline

On 28 December 2026 I watched every connection the app makes while it reads, classifies and answers. It turned up two leaks, both fixed. No document text was ever sent:

- The website loaded its fonts from Google each time it was opened.
- Loading the search model asked huggingface.co for a newer version every time. Now the copy on the computer is used, and the internet only for the first download.

After the fixes there were none: not from the program while it read, classified and answered, and not from the website in the browser. A test now fails if a web address is added to the app. Ollama is a program of its own and was not watched.

### The date of an invoice

A bill often shows several dates: when it is due, when goods were shipped, and stamps such as "Received". Before, the app took the first one on the page. `pipeline/dates.py` now looks for the label "Invoice date" or "Date", next to the date or above it, and lets several readings of the page vote.

I read the dates of 108 old scanned invoices by eye (`evaluation/invoice_dates.csv`). The rule was tested three times on invoices it had never seen, with changes in between:

| Unseen invoices | Mac: first date | Mac: new rule | Tesseract: first date | Tesseract: new rule |
|---|---|---|---|---|
| First test, 35 | 14 | 19 | 14 | 12 |
| Second test, 22 | 12 | 11 | 8 | 8 |
| **Third and last test, 23** | 13 | **20** | 11 | **13** |

- The second test showed that most of the first gain came from tuning on pages I had already seen. After that, two general rules were added: a date at the top beats one next to a signature, and of two equal candidates the earlier one wins, because a bill is due later than it is written.
- 23 pages are few. Expect somewhere between the three results.
- Some pages in this folder are cheques or forms without an invoice date. The app then sometimes shows another date from the page.

Repeat the last one with `python -m evaluation.evaluate_invoices --dates --split final`.

### Indian documents, Hindi and Telugu

**English documents from India (28 December 2026).** `pipeline/india.py` and new rules in `pipeline/extractor.py` add:

- Dates such as `1-Apr-24`, `5th Apr 24` and `15.03.24`, and amounts such as `1,450/-`, `₹40 L` and `Rs 2.5 Cr`. Before, `Rs 2.5 Cr` was read as `Rs 2.5`.
- GSTIN, PAN and IFSC numbers. The last character of a GSTIN is worked out from the others, so a misread `O` or `0` is repaired, and a number that can't be right gets a `?`.
- **The total in words**, such as "Rupees Two Thousand One Hundred and Seventy Five Only". It is compared with the total in digits. If they differ, the user is asked to check. This works in Hindi too, as in "दो हजार एक सौ पचहत्तर रुपये मात्र".

I had no real Indian bills to test with, only examples I wrote in the usual layouts. The rules were also run over the text of about 17,000 old American scans, to look for false alarms: all 20 amounts in words that were found there are right. On the 190 practice invoices, Tesseract's totals went from 67 to 70 of 138.

**Scans in Hindi and Telugu.** Read as English, they gave nonsense. The app now recognises the script (`pipeline/languages.py`):

| Page | On a Mac | On other computers |
|---|---|---|
| Hindi | Read by macOS, nothing to install. Tesseract's `hin` file is the backup | Needs Tesseract's `hin` file |
| Telugu | Needs Tesseract's `tel` file | Needs Tesseract's `tel` file |

- Without the file, the app says which one is missing instead of showing nonsense.
- Four Hindi pages I made (a bill, a letter, a notice and a mixed invoice) were read almost without mistakes. They are clean computer-made pages. Real scans will be harder, and are not tested yet.
- None of 265 English scans was mistaken for Hindi or Telugu. 43 of the last 175 were unclear enough to be checked this way.
- **Types in Hindi and Telugu (29 December 2026).** The text model only knows English. For other languages, `pipeline/meaning.py` uses Qwen3-Embedding-0.6B, the same optional model as for searching in Hindi. It turns a text in any language into numbers for its meaning, and a small layer (0.1 MB) learned the types from English documents only. On 60 short documents that I wrote, Hindi was right 28 of 30 times and Telugu 24 of 30. It answered 35 of the 60 without asking, and all 35 were right. Its confidence was adjusted on these same 60, and real documents will be harder. Without the embedding model, the type is marked as a guess, as before.
- On a Mac, the first Hindi page took 47 seconds, because macOS loads its Hindi reader once. After that it was about 2 seconds a page.
- A page that mixes English and Hindi is still read as English only, if enough of its words are clear.
- **Telugu scans can be read since 29 December 2026.** 60 short documents that I wrote in Hindi and Telugu (`evaluation/hindi_telugu_types.csv`) were drawn as slightly turned, blurred and noisy pages. Letters that came out right: Telugu 97% (Tesseract), Hindi 98% (Tesseract) and 99% (macOS). So a Mac keeps using its own reader for Hindi.
- Short pages, such as slides or a small budget, were often not recognised as Hindi or Telugu. With a smaller limit in Tesseract's detector, 42 of 45 test pages are recognised (40 before).
- A page that is still missed would be read as English nonsense, and the app could sound sure about its type. So an unclear page is now also read in Hindi and Telugu, if their files are installed. If one of them gives at least 10 clear words, and twice as many as English, it is used. All 36 test pages were found this way, and none of 34 unclear pages with English handwriting.
- As scans, through the whole app, 27 of the 30 Hindi and 23 of the 30 Telugu documents got the right type. All 29 that it did not ask about were right.
- **Not solved:** other languages, such as Tamil or Bengali, are still read as English nonsense, and the type may then be wrong without a question. Tesseract's detector is not reliable enough to refuse them: it was fairly sure of Arabic or Bengali on some of 397 English pages.

**Questions about Hindi documents.** I wrote 14 short Hindi documents with 28 questions, each in Hindi and in English (`evaluation/hindi.csv`), and mixed them with the 45 English samples. Right passage in the top 3:

| Search model | Hindi questions | English questions about Hindi pages | English questions, English pages |
|---|---|---|---|
| all-MiniLM-L6-v2 (current) | 24 of 28 | 3 of 28 | **50 of 50** |
| Qwen3-Embedding-0.6B | **28 of 28** | **26 of 28** | 50 of 50 |

- The current model finds Hindi pages mostly by their exact words. It can't connect an English question with a Hindi page.
- The bigger model is free to use, but it is a 1.2 GB download and about 30 times slower on the processor. So it is a choice, not the default: set `embedding_model: "Qwen/Qwen3-Embedding-0.6B"` in `config.yaml`. Folders are then read again.
- With the right page given, Qwen2 1.5B (light mode) answered 21 of 28 Hindi questions right. It mixes up names. **Qwen2.5 7B (better mode) answered all 28**, and 27 of 28 when asked in English about the Hindi page, counted by reading its answers.
- These are practice numbers, on short and clean text that I wrote myself.

Repeat it with `python -m evaluation.evaluate_search --hindi`.

### Questions about a whole folder

`python main.py --folder PATH --ask "..."` answers from all documents of a folder, and so does the Folder tab of the website (`pipeline/library.py`). Every answer says which file and page it comes from. What was read is saved in a hidden folder named `.documind` inside that folder, so each document is read only once, and again only when it changes.

A passage such as "Total: $4,490.10" doesn't say which invoice it belongs to. So every passage is searched together with the start of its document and the file name.

| 50 practice questions, 45 files | All joined into one text | As a folder |
|---|---|---|
| Right passage first | 37 | **46** |
| Right passage in the top 3 | 46 | **50** |
| Right answer, Qwen2 1.5B (current, light mode) | 44 | 46 |
| Right answer, Qwen2.5 7B (better mode, for 16 GB) | not run | **50** |
| Says "cannot find" (5 questions without an answer), 1.5B | 4 | 4 |
| The same, 7B | not run | **5** |

- These are practice questions, used while building this, so expect less with other documents. The unseen half was already used up on 28 December.
- **Better mode:** Qwen2.5 7B got every one of these questions right. It needs about 5 GB of memory and took about 6 seconds a question on an Apple M4, while the Mac was also busy with other work. Its licence (Apache 2.0) allows any use. Set `llm_model: "qwen2.5:7b"` in `config.yaml`.
- Qwen2.5 3B got 48 of 50 and 5 of 5, but its licence allows research only, so it is not used here.
- The website shows the Folder tab only when it is opened on the computer it runs on. Anyone else could otherwise look into every folder.

Repeat it with `python -m evaluation.evaluate_search --folder`.

### Whole folders

`python main.py --folder PATH` reads every document in a folder and writes one line about each into a CSV file: the type, how sure the app is, the date, the total and other details (`pipeline/folder.py`). The column `please_check` says what a person should look at. Each line is saved at once, so the work can be stopped and continued later.

In a real run, 48 files took 39 seconds. The type was right for 35 of the 45 clean sample PDFs, and 30 of the 48 files were marked to check. Both models learned from old scans, so they are less sure about modern digital files. Better training data for those is still missing.

## 5. Bugs found

Line numbers are from before the fixes.

### Serious (all 5 fixed on 26 December 2026, tests in `tests/test_pipeline.py`)

1. **Image upload fails.** `parser.py:44` looks for `models.tesseract_path`, but `config.yaml` calls it `tesseract.path`. It falls back to `/usr/local/bin/tesseract`, which does not exist on this Mac. Every image upload ends in an error.
2. **Scanned PDFs return nothing.** There is no OCR fallback (`parser.py:58`). The website shows no error either.
3. **Users can see each other's documents.** The website shares one search index between all visitors (`app.py:234`), and the API does the same (`api.py:72`). With two users at once, 25 of 30 requests got the wrong document or failed.
4. **Invoice number is wrong on all 3 sample invoices.** It returns `OICE`, because `INV` matches the start of the word `INVOICE` (`extractor.py:53`).
5. **Invoice total can return the subtotal.** This was wrong on 2 of the 3 sample invoices: 3,977.00 instead of 4,490.10, and 13,200.00 instead of 14,421.00 (`extractor.py:147`).

### Medium (all fixed on 26 December 2026, except 14)

6. Dates and invoice numbers are reported as phone numbers, such as `2024-01-15` (`extractor.py:47`).
7. No support for `₹`, `Rs.`, or dates like `15 January 2024`.
8. Resume name comes out as `RESUME` on all 3 samples, and `scikit-learn` splits into two skills.
9. A letter's date can change between runs on the same file, because `list(set(...))` has no fixed order (`extractor.py:102`).
10. Tables in DOCX files are skipped. HTML-only emails come out empty or full of tags.
11. For `.eml` files, From, To and Subject are read but never reach the extractor.
12. `/api/extract` never passes the document type, so API users never get invoice or resume fields. *Fixed: callers can now send `doc_type`.*
13. Uploading a changed file with the same name shows the old result (`app.py:331`).
14. Long documents are judged on their first 512 tokens only. *Tried on 28 December 2026: reading all of it was worse, so this stays.*
15. The API has no login, no file size limit, and accepts requests from any website.

22. **A PDF could make the app hang for ever.** Some programs, such as LibreOffice, list the pictures of the whole document on every page, and the PDF library then followed every combination. Found on 28 December 2026 with real slides. *Fixed: only pictures that are really drawn on a page are read.*

### Small

16. The model runs twice for every classification. *Fixed.*
17. The chunker adds a small duplicate chunk at the end of most documents.
18. Training cleans OCR text but the app does not. On the 600 images this made little difference (70.7% raw, 68.7% cleaned).
19. "100% offline" is not fully true: the website loads Google Fonts, and the embedding library contacts Hugging Face at startup. No document content is sent. *Fixed on 28 December 2026 ("Really offline" in section 4).*
20. `fpdf2` is missing from `requirements.txt`, and there are no automated tests for the parser, extractor or RAG.
21. **`main.py` is not in git**, and about 30 other changes are uncommitted.

## 6. Decisions (quiz Part A, 26 December 2026)

| Question | Decision |
|---|---|
| Purpose | Open source first. Startup stays open for later. |
| Users | General purpose, not one profession |
| Document types | Keep all 15. Detailed extraction starts with invoices and budgets. |
| Privacy | Fully offline |
| Computer | Two modes: light (8 GB) and better (16 GB) |
| Languages | English, Hindi and Telugu first, more later |
| When unsure | Ask the user to check |
| Version 1.0 target | At least 90% classification accuracy on unseen English documents |
| Usage | One file, and whole folders |
| Time and hardware | About 3 hours a day, on one MacBook |

What these decisions mean:

- **90% needs page layout.** *Reached 89.9% for old scans on 28 December 2026 with a picture model instead.* Text-only RoBERTa reaches about 90% only with the full 320,000-image training set. The plan is LiLT, which adds layout to RoBERTa, is MIT licensed, and reports 95.68% on RVL-CDIP with full training data. Expect less with our 40,952 images.
- **LayoutLMv3 is out.** Its non-commercial licence would restrict both open-source users and a later startup.
- **Training fits the MacBook.** Fine-tuning RoBERTa on its GPU ran at 5.3 documents per second at 512 tokens. That is about 2 hours for 7,500 documents over 5 epochs. LiLT has not been timed and will be slower. Reading 30,000 images with OCR takes about 1 to 2 hours, once.
- **`Report` is a weak spot.** It has only 265 images, against about 2,400 or more for every other type.
- **Hindi and Telugu have no training data yet.** Reading and question answering can come first. Classification needs labelled documents, and I found no ready-made set. The Tesseract packs for both languages are also not installed yet.
- **All 15 types and all users need a plug-in design.** One file per document type, so contributors can add a type without touching the rest.

## 7. Roadmap

### Phase 0: Fix what is broken
Done. Every fix has an automated test in `tests/test_pipeline.py`. Bug 14 moves to Phase 2.
**Done when:** images and scanned PDFs work, and all 15 invoice, email, letter, memo and resume samples extract correctly.

### Phase 1: Measure honestly
- **Done:** a locked test set. `evaluation/splits.csv` holds 1,445 test images, 1,420 validation images, and 432 to skip because they are copies or placeholders. Everything else is for training, and the training script respects this.
- **Done:** `python -m evaluation.evaluate` scores a model and records it in `evaluation/results.csv`.
- **Done for invoices and budgets:** 230 scanned invoices in `evaluation/invoices.csv` and 180 scanned budget pages in `evaluation/budgets.csv`, with their correct answers.
- **Done for questions:** 100 questions with answers and 10 without, in `evaluation/questions.csv`.
- Label documents of other types for extraction.

**Done when:** any change can be judged by a number.

### Phase 2: Improve classification
In this order, measuring after each step:

1. **Use more data.** Done on 27 December 2026: a second model trained on up to 500 images per type, averaged with the first. The final test went from 72.4% to 77.9%. Done again on 28 December 2026 with up to 1,000 per type and upright pages: 82.2%. There are about 2,500 images per type, so more is possible.
2. **Train on the Mac's GPU** instead of CPU, and run OCR once and save it. Done: about 3 hours for 6,957 images.
3. **Read more than the first 512 tokens** of long documents. Tried on 28 December 2026 and dropped, because it was worse (section 4).
4. **Look at the page.** Done on 28 December 2026 with a small picture model: 89.9% on the final test. LiLT (`SCUT-DLVCLab/lilt-roberta-en-base`), which uses the position of each word, was the first plan and may still add something. It has to be downloaded first.
5. **Send low-confidence documents to a person** instead of guessing. Done on 26 December 2026: below 90% confidence, the app asks the user to check the type.

**Done when:** at least 90% on the locked English test set. On 28 December 2026 it reached 89.9%, give or take 1.6%. That is as good as there for old scans. Version 1.0 also needed a test set of modern documents. Done on 29 December 2026: 94.2% on 501 real modern pages. They have no reports, slides or advertisements, so those still need real test documents.

One caution: some labels are wrong, so no model can reach 100%. Published research estimates about 8% wrong labels in the RVL-CDIP test set. In 60 of our test images checked by eye, at least 3 were clearly wrong, such as a hotel invoice filed under `budget`. So 90% here is close to the best possible. On 31 December 2026 the labels were corrected from a published list. With the right labels, the same models score 90.7% on 1,342 of these pages.

### Phase 3: Improve extraction
Why it is needed: the rules work on clean documents, but often fail on old scans. Started on 27 December 2026 with invoices and budgets, one file per type (results in section 4). On a Mac, the app now also uses the text reader built into macOS.

Next:

- Keep regex for fixed formats such as emails and GST numbers.
- Done for items that add up. Next: items on harder scans, perhaps with a local LLM that returns JSON.
- **Who sent the invoice: tried on 28 December 2026 and dropped.** Picking the biggest line at the top that looks like a company was right for only 16 of 42 old scans. Many names are logos in fancy letters, which the text readers get wrong. For now, a name is only shown after a label such as "Vendor:". A model that looks at the picture may do better.
- Check the results with rules. Done for budgets and invoices, where the amounts must add up.
- Done for scanned invoices and budgets on the website: the number, the date and the total are marked on the page in colour (`pipeline/highlight.py`), so a mistake is easy to spot. In a budget, amounts that were hard to read are red. Digital PDFs can't be shown as pictures yet.

### Phase 4: Improve question answering
- Add a reranker (`bge-reranker-v2-m3` is already downloaded on this Mac).
- Done: combine keyword search with vector search, for things like invoice numbers.
- Done: show page numbers in answers. Next: split the text by headings and paragraphs.
- Done: process a whole folder into one list, and ask across all of it, with an index saved to disk.
- Done: a light and a better mode, explained in `config.yaml`. Done on 29 December 2026: the app chooses the mode by itself from the memory of the computer (`pipeline/computer.py`).

Technical warning: FAISS and PyTorch each bundle their own OpenMP library. The current app ran fine in repeated tests, but adding a reranker on CPU crashed Python. Setting `OMP_NUM_THREADS=1` or running it on the GPU avoids this.

### Phase 5: Hindi and Telugu
- Done: read Hindi scans on a Mac, and recognise Telugu ones. Done: read Telugu scans with Tesseract's `tel` file. Next: test with real scans.
- Done: support `₹`, Indian dates, lakhs and crores, GSTIN, and totals in words.
- Done: search with a multilingual embedding model, as a choice in `config.yaml`.
- Done: sort Hindi and Telugu documents by type, with a model that learned from English only. Next: real Hindi and Telugu documents, to test it and to learn from.

### Phase 6: Open-source release
- Done: a contributor guide with "how to add a document type" (`CONTRIBUTING.md`), and automated tests on every change (`.github/workflows/tests.yml`). All tests pass on a fresh copy without models, data or internet. On GitHub itself they have not run yet.
- Done on 29 December 2026: an installer (`install.sh`), a start script, a Docker file (not built yet), and a safe download of the trained models (`pipeline/get_models.py`), which checks each file's fingerprint.
- Next: publish the trained models with their real scores. The training images are not published.

### Later, if it becomes a startup
Accounts, per-user storage, an audit log, and one paying group of users to focus on.

## 8. Sources

- Text-only and layout results on RVL-CDIP: [StructuralLM](https://arxiv.org/pdf/2105.11210), [LayoutLM](https://arxiv.org/pdf/1912.13318), [VLCDoC](https://arxiv.org/pdf/2205.12029)
- Label errors in RVL-CDIP: [Larson et al., 2023](https://arxiv.org/html/2306.12550v1), [Larson and Leach, 2026](https://arxiv.org/html/2610.32126v1), [corrected labels](https://huggingface.co/datasets/stefan-hf/rvlcdip-label-fixes) (CC BY 4.0)
- LiLT: [paper](https://arxiv.org/pdf/2202.13669), [model and MIT licence](https://huggingface.co/SCUT-DLVCLab/lilt-roberta-en-base)
- LayoutLMv3 licence: [Hugging Face](https://huggingface.co/microsoft/layoutlmv3-base/commits/main/README.md)
