# Contributing to DocuMind AI

Thank you for helping! Bug reports, fixes, new document types and better documentation are all welcome.

## Set up

Follow the installation steps in the [README](README.md). Then run the tests. They need no trained model, no dataset and no internet:

```bash
python -m unittest tests.test_pipeline tests.test_evaluation
```

They should all pass before and after your change.

## Rules

1. **Everything stays offline.** Documents are private, so no code may send anything out. A test checks the app for web addresses.
2. **Every fix comes with a test** that fails without it. Add it to `tests/test_pipeline.py`.
3. **Claims need numbers.** If a change should make DocuMind better, measure it before and after:

   | What you changed | How to measure it |
   |---|---|
   | Document types | `python -m evaluation.evaluate --name "what you changed"` |
   | Document types, with your own files | `python -m evaluation.evaluate_own FOLDER` |
   | Invoices | `python -m evaluation.evaluate_invoices` |
   | Budgets | `python -m evaluation.evaluate_budgets` |
   | Search and answers | `python -m evaluation.evaluate_search` |

4. **The test pages are locked.** Work with the practice pages only. Use `--split test` or `--split final` once, for a finished change. Never edit `evaluation/splits.csv`.
5. **When the app is unsure, it asks.** A wrong answer that looks sure is worse than a question.
6. **No private documents** in the project, in issues or in tests. Make up an example instead.

## Read details from another document type

DocuMind knows 15 types, but reads details only from some of them. To add one:

1. Write a method such as `_extract_letter_entities` in `pipeline/extractor.py`, and call it in `extract_all`. If it needs more than a few rules, give it its own file, as in `pipeline/invoice.py`.
2. Return only what was found. Leave out anything that is a guess.
3. Add the new name to the lists of `..._entities` in `app/app.py` and `main.py`.
4. Add tests with a clear example, a messy one, and one where nothing should be found.

## Before you open a pull request

- Say what changed for the user, in simple words.
- Give the scores from before and after, if there are any.
- Check that new packages have a licence that allows open-source and business use.
