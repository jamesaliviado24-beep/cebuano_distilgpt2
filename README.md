# Teaching DistilGPT2 Cebuano

NLP course project, University of San Jose-Recoletos.
**Members:** Aliviado, James L. · Potot, Miquael Dominic K. · Romano, Ethan

DistilGPT2 was trained on English. Its tokenizer cuts Cebuano words into English pieces
(*maayong* → *ma | ay | ong*), so it reads and writes Cebuano badly. We gave it a **Cebuano tokenizer**,
let it **learn the Cebuano words first**, then fine-tuned it with **LoRA**.

## Steps so far

| Step | Notebook | What it does |
|---|---|---|
| 0 | `notebooks/Step0_Baseline.ipynb` | Baseline: how GPT-2's tokenizer splits Cebuano, loss on Cebuano text, sample outputs |
| 1 | `notebooks/Step1b_Cebuano_Tokenizer.ipynb` | Train a 12,000-token Cebuano tokenizer → Stage 1: only the word embeddings learn → Stage 2: LoRA (r=16) |
| Demo | `notebooks/Demo_Cebuano_Model.ipynb` | Load our final model and generate Cebuano from any prompt (greedy and top-p) |

## Results (Step 0: the problem)

The untouched DistilGPT2 does not know Cebuano:

- **Fragmentation:** 8 Cebuano words average **3.75** tokens each (*maayong* → *ma | ay | ong*); their English translations average **1.00**.
  On real text: Cebuano **1.98** vs English **1.09** tokens per word (1.8× as many).
- **Perplexity** on held-out Cebuano: loss **5.41**, perplexity **223.7**.
- **Generation:** it repeats the prompt (*"sa sa sa sa…"*, *"kong kong kong…"*) or drifts into English.

## Results (Step 1)

| | Untouched DistilGPT2 | Our Cebuano model |
|---|---|---|
| Tokens per Cebuano word (held-out text) | 2.32 | **1.57** |
| Loss per character (lower = better) | 2.05 | **1.31** |
| Real Cebuano words in outputs | 70% | **89%** |
| English share in outputs | 14% | **1%** |

- 8 test words (*maayong, salamat, gihigugma, ...*): 3.75 → **1.00** tokens per word.
- Stage 1 alone (only the embeddings learn) lowered the held-out loss from 2.02 to 1.35 per character; Stage 2 (LoRA) to 1.31.
- Of the 12,000 Cebuano tokens, 5,083 were copied from GPT-2 and 6,917 started as the average of their GPT-2 pieces.
- Loss is compared **per character**, because the two tokenizers cut text into different numbers of tokens.
- Charts: `results/step1b_learning_curve.png`, `results/step1b_comparison.png`.

## How to run

1. Put the project folder on Google Drive as `My Drive/cebuano-distilgpt2/`, with `data/train.txt` and `data/val.txt`.
2. Open each notebook in Google Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**: Step 0, then Step 1.
3. Trained models are saved to `models/` on Drive (not in this repo; the notebook recreates them).

**Corpus:** Cebuano news text (Cebu local and national news, about 2017–2022), one paragraph per line.
`data/train.txt`: 19,300 lines, 1.37 million characters. `data/val.txt` (held out, never trained on): 923 lines, 71,000 characters.
The text files are not included in this repo.

## Next

Step 2 (decoding strategies + KV cache), Step 3 (DPO with our own preference pairs), Step 4 (architecture note).

## Tools and honesty note

Built with Hugging Face `transformers`, `tokenizers` and `peft`, with AI assistance (Claude) for writing code.
We ran every notebook and checked the results ourselves.
