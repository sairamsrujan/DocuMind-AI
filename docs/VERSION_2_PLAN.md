# DocuMind 2.0: the plan

Written 30 December 2026, after reading all the code, researching current models and testing ideas on practice pages. The locked exams were not used.

## 1. Where the project is now

Version 1.0 is finished and online: sorting, details, questions, folders, Hindi and Telugu, a website, a terminal app and a web service.

| Measured | Score |
|---|---|
| Modern pages, locked exam (501 pages, 12 types) | 94.2% |
| Old scans, locked test (1,445 pages, 15 types) | 89.1% |
| Invoice totals on unseen hard scans | 21 of 31 |
| Questions answered right, better mode (unseen half) | 50 of 50 |

## 2. What is still missing

| Gap | Why it matters |
|---|---|
| About 1 in 10 labels of the old scans is wrong (two studies of 2026) | The models learned from wrong answers, and the 89.1% is partly the labels' fault |
| When a user corrects a type, the correction is forgotten | The app never gets better from use |
| Only 15 fixed types | A user can't add "rental agreement" or "bank statement" |
| The answer models are from 2024 | Newer ones are smaller and can also read pictures |
| 10 of 31 hard invoice totals are missed or wrong | Weakest detail |
| No real test documents for reports, slides, adverts, Hindi and Telugu | Those scores are unknown |
| Docker was never built, package versions are not fixed, no automatic score check on GitHub | Needed to call it production-ready |

## 3. What the research says

### Decision models (Jev, Google's Gemini Decisions)

A decision model doesn't write text. It gets a list of options and returns one, with a probability. That makes it fast and cheap.

| | Offline? | Price | Notes |
|---|---|---|---|
| Jev (TypeSafe AI, September 2026) | No, online only | $0.042 per million tokens | Weights are not published |
| Gemini Decision 1 (Google) | No, online only | $0.10 per million tokens | On Google's free plan, files may be used to improve products and be read by people |
| Clef-Flash 9B (Cloudflare), Torchcast 4B | Yes, but made for NVIDIA cards | Free, Apache 2.0 | No tested way to run them on this Mac |
| Visual Jev 4B | Yes, runs on Apple chips | Free, Apache 2.0 | An add-on for Qwen3-VL 4B, the family DocuMind already uses |
| Laya (0.4B) | Yes, also without a graphics card | Free, Apache 2.0 | Weak without training on your own types |

- **For fixed types, a trained model is still better.** In one study a trained model had the best score on every labelled test but one. In another, both were within 1.6 points.
- **Sending documents to Jev or Google would break DocuMind's main promise**, so version 2 uses the idea, not the services.

### The same modern pages, tested by others

"Data Quality in RVL-CDIP" (Larson and Leach, 2026) tested many models on all 1,002 pages of RVL-CDIP-N. Our exam is 501 of them.

| Model | Learned from the old labels | Learned from corrected labels |
|---|---|---|
| Word counts + SigLIP picture model, one simple layer | 89.8% | **97.3%** |
| LayoutLMv3 (not for business use) | 83.7% | 97.2% |
| LayoutLM (MIT licence) | 91.0% | 96.7% |
| RoBERTa, the kind DocuMind uses | 88.8% | 92.5% |
| Jev, looking at the page | 95.4% (no training) | |

Our 94.2% can't be compared exactly: it averages over types, uses half of the pages, and our model also learned from 252 other pages of this collection. Still, the direction is clear: **corrected labels and a model that sees the page.**

## 4. What I tested on this Mac

| Idea | Result on practice pages | Use it? |
|---|---|---|
| Look at 24 old scans where the app was "sure but wrong" | In about 13, the app is right and the label is wrong (my own reading) | Correct the labels first |
| Small model: words + CLIP pictures, 2,176 old pages | 74.7% on modern pages | Not alone |
| The same, plus 252 modern pages, trained in seconds | **95.2%** on modern pages | Shows that learning from a user's corrections can work |
| How many corrections does it need? | 2 of each type: 84.9%, 5: 90.4%, 10: 93.4%, 20: 94.8% | Yes, this is step 4 |
| Teach it a type it has never seen (average of 6 types) | With 10 examples it finds 76%, with 20 it finds 83%. False alarms: 0.2% or less | Yes, this is step 4 |
| That model together with today's app | 96.0%, against 96.4% for the app alone | No gain. It needs clean labels and a stronger picture model |
| Sort search results again with a reranker (bge-reranker-base) | Right passage in the top 3: 49 of 50, before 46 | Yes, in better mode (about 0.9 s a question) |
| Home-made decision model: Qwen3-VL 4B answers with one letter and its probability | On the 39 pages where the app is unsure, it is right alone on 29, the app on 32. But **where both agree (23 pages), all 23 are right** | Yes, as a second opinion. The app would ask about 16 of 249 pages instead of 39. About 17 s for each unsure page. *This did not hold up with the newer models, see step 3 below* |

These scores count pages, not types, so they are a little higher than the ones in the README.

## 5. The steps

| Step | What | Done when |
|---|---|---|
| 1. Clean labels | Use the published corrections (17 MB, CC BY 4.0), drop wrong pages and copies, train both models again | The modern exam is above 94.2%, and old scans have a second score with corrected labels |
| 2. Better eyes | Replace the page-look model by SigLIP 2 (Apache 2.0), so it also helps on modern pages. Compare with LayoutLM (MIT) | It beats step 1 on practice pages. Target: 96 to 97% on the exam |
| 3. Second opinion | On unsure pages, ask the offline decision model. If both agree, don't ask the user. Better mode only, and nothing to download | It asks less than 8% on the exam (16% now), and is still right at least 98% of the time when it doesn't ask |
| 4. Learns from you | Save corrections on the computer, and train a small top layer in seconds. Let users add their own types | With 20 examples, it finds at least 90% of a new type (83% in the first test) |
| 5. One newer model | Qwen3.5 4B (Apache 2.0, 3.3 GB) for answers and pictures, instead of two models with 8 GB | At least as good on the 100 questions and on the invoices |
| 6. Better reading | Compare PaddleOCR-VL 1.8 (Apache 2.0) and Indra with today's readers on invoices, Hindi and Telugu | More than 21 of 31 totals right |
| 7. Folder assistant | Questions such as "which invoices above ₹50,000 are due this month?", answered from a table and with its sources. The same tools as an MCP server, so other AI apps can use DocuMind on the same computer | A test set of folder questions, with a score |
| 8. Production | Docker built by GitHub, fixed package versions, a score check on every change, a speed report, a short demo video | A new user is running in 10 minutes |

### Step 1, done on 31 December 2026

| Locked pages | Models of version 1 | Trained on corrected labels |
|---|---|---|
| Modern exam (501) | 94.2%, asks 16% | 94.1%, asks 9% |
| Old scans, corrected labels (1,342) | 90.7%, asks 22% | 92.4%, asks 16% |

**The goal of more than 94.2% on the modern exam was not reached.** The new models are better on old scans and ask less often, but they are not more accurate on modern pages. The app now uses them, because fewer questions at the same accuracy is worth having. The details are in [ANALYSIS_AND_ROADMAP.md](ANALYSIS_AND_ROADMAP.md).

What this means for the next steps: the text model has little left to gain on modern pages, and the look of the page is only used for black and white scans. Step 2, a picture model that also understands modern pages, is the best chance for more accuracy.

### Step 2, done on 31 December 2026

| Locked pages | Without | With SigLIP 2 (small version) |
|---|---|---|
| Modern exam (501) | 94.1%, asks 9%, 11 sure but wrong | **96.6%**, asks 6%, 2 sure but wrong |
| Old scans, corrected labels (1,342) | 92.4%, asks 16%, 24 sure but wrong | **93.7%**, asks 17%, 11 sure but wrong |

**The target of 96 to 97% on the exam was reached, and it is built into the app.** It helps scans and photos. Drawing a picture of digital PDFs was tested too, and made them slightly worse, so they are still sorted by their words. LayoutLM was not compared. The details are in [ANALYSIS_AND_ROADMAP.md](ANALYSIS_AND_ROADMAP.md).

### Step 3, done on 31 December 2026, as a hint only

**The goal was not reached.** On 197 unsure practice pages, both models agreed on 82 and were right on 67 of them (82%). That is too few to stop asking the user, so the second opinion never decides. It is now a button on the website, "Take a second look". The details are in [ANALYSIS_AND_ROADMAP.md](ANALYSIS_AND_ROADMAP.md).

### Step 4, done on 31 December 2026

The app remembers corrections and learns types of the user's own. With 20 examples, it finds 83% of a hidden type on scans and 76% by text alone, on average. The goal was 90%. The details are in [ANALYSIS_AND_ROADMAP.md](ANALYSIS_AND_ROADMAP.md).

Rules that stay: everything offline, each exam once per finished setup, and nothing goes online without a yes.

## 6. Sources

- Labels: [Data Quality in RVL-CDIP](https://arxiv.org/html/2610.32126v1), [Revising RVL-CDIP](https://arxiv.org/abs/2606.31446), [corrected labels](https://huggingface.co/datasets/stefan-hf/rvlcdip-label-fixes)
- Decision models: [benchmark against trained classifiers](https://arxiv.org/abs/2610.00346), [Clef study](https://arxiv.org/abs/2612.08250), [guide](https://arxiv.org/abs/2610.33775), [Google's codelab](https://codelabs.developers.google.com/codelabs/discriminative-models), [Google's terms](https://ai.google.dev/gemini-api/terms), [Visual Jev 4B](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft), [Laya](https://huggingface.co/convaiinnovations/laya)
- Reading and answering: [PaddleOCR-VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8), [Indra](https://github.com/datalab-to/indra), [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B), [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), [LayoutLM](https://huggingface.co/microsoft/layoutlm-base-uncased)
- [Model Context Protocol](https://modelcontextprotocol.io/)
