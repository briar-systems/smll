# record what Hugging Face computes for the sentences the demo's --check embeds, into reference.json next to this
# script: the token ids, the first components of each sentence vector and every pairwise similarity. needs torch
# and transformers, and data from fetch.sh
#
# usage: python demo/embed/reference.py
import json, pathlib

import torch
from transformers import BertModel, BertTokenizerFast

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "out" / "data"
LIMIT, HEAD = 256, 8

# plain sentences, then text that exercises every rule of the tokenizer: accents and case, punctuation, long and
# unknown words, ideographs, scripts without case, symbols, every kind of whitespace and invisible character,
# syllables that decompose, a text past the limit, and nothing at all
SENTENCES = [
    "How do plants make their food?",
    "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar and oxygen.",
    "The stock market fell sharply after the announcement.",
    "Café Müller's naïve résumé — déjà vu, ÀÉÎÕÜ!",
    "Tokenization of unbelievably long antidisestablishmentarianism-like words, e.g. pneumonoultramicroscopic.",
    "日本語のテキストと中文字符 mixed with English",
    "Emoji 😀 and symbols © ™ € $100.50 #hashtag @user 3×4≠13",
    "İstanbul'da ÇAY içmek; Ελληνικά, русский язык, עברית, العربية",
    "tabs\tand\nnewlines\r\nand   spaces\u00a0nbsp\u200bzero-width\u00adsoft\u3000wide\x0bvertical",
    "한국어 텍스트를 임베딩합니다",
    "ǅ ß ﬁ Ω ǰ ΐ ẛ̣ Ⅷ ａｂｃ ＡＢＣ",
    "a" * 120 + " then a word",
    "many words " * 150,
    "",
]

tokenizer = BertTokenizerFast.from_pretrained(str(DATA), do_lower_case=True)
model = BertModel.from_pretrained(str(DATA), add_pooling_layer=False).eval()

batch = tokenizer(SENTENCES, padding=True, truncation=True, max_length=LIMIT, return_tensors="pt")
with torch.no_grad():
    hidden = model(**batch).last_hidden_state

mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
scores = vectors @ vectors.T

sentences = []
for i, text in enumerate(SENTENCES):
    count = int(batch["attention_mask"][i].sum())
    sentences.append({"text": text, "ids": batch["input_ids"][i, :count].tolist(), "head": vectors[i, :HEAD].tolist()})

out = {"sentences": sentences, "scores": scores.tolist()}
(HERE / "reference.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")
print([len(s["ids"]) for s in sentences], scores[0, :3].tolist())
