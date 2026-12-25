# values PyTorch and Hugging Face produce for one of the instruct models, for the chat demo to check itself against
#
# usage: python demo/chat/reference.py [135M|360M|1.7B|Qwen2.5-0.5B]
import json, pathlib, sys

import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
SIZE = sys.argv[1] if len(sys.argv) > 1 else "360M"
MODEL = f"Qwen/{SIZE}-Instruct" if SIZE.startswith("Qwen") else f"HuggingFaceTB/SmolLM2-{SIZE}-Instruct"
TOP, GREEDY = 10, 40

# questions and the answers given to them alternate, ending on a question
CONVERSATIONS = [
    ["What is the capital of France?"],
    ["Write one sentence about the sea."],
    ["What is 12 times 345? Answer with the number only."],
    ["Translate \u201ccaf\u00e9 au lait\u201d to English.\n\nKeep it short."],
    ["List three colors.", "Red, green and blue.", "Now list three animals."],
]

source = HERE / "out" / "data" / SIZE
tok = AutoTokenizer.from_pretrained(source)
model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32).eval()

prompts = []
with torch.no_grad():
    for messages in CONVERSATIONS:
        chat = [{"role": "assistant" if i % 2 else "user", "content": m} for i, m in enumerate(messages)]
        text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        best = torch.topk(model(torch.tensor([ids])).logits[0, -1], TOP)

        seq, greedy = list(ids), []
        for _ in range(GREEDY):
            greedy.append(int(model(torch.tensor([seq])).logits[0, -1].argmax()))
            seq.append(greedy[-1])

        prompts.append({"messages": messages, "text": text, "ids": ids,
                        "top": [[int(i), float(v)] for v, i in zip(best.values, best.indices)],
                        "greedy_ids": greedy, "greedy_text": tok.decode(greedy)})
        print(repr(tok.decode(greedy)))

out = HERE / "reference" / f"{SIZE}.json"
out.write_text(json.dumps({"source": {"model": MODEL, "torch": torch.__version__,
                                      "transformers": transformers.__version__}, "prompts": prompts}, indent=1) + "\n")
