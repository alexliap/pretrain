"""Usage: python check_training.py <start-model> <trained-model>"""
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

start_id, trained_id = sys.argv[1:3]
# Not MPS: the many different sequence lengths below make it run out of memory.
device = "cuda" if torch.cuda.is_available() else "cpu"

start = AutoModelForCausalLM.from_pretrained(start_id, dtype=torch.float32).state_dict()
model = AutoModelForCausalLM.from_pretrained(trained_id, dtype=torch.float32)
same = total = 0
for name, new in model.named_parameters():
    old = start[name]
    same += (new[: old.shape[0]] == old).sum().item()  # the base model has 3 fewer embedding rows
    total += old.numel()
print(f"weights unchanged: {100 * same / total:.1f}%")

tok = AutoTokenizer.from_pretrained(trained_id)
eot = tok.convert_tokens_to_ids("<|eot_id|>")
rows = load_dataset(
    "alexliap/typakos-sft-dataset",
    data_files={"validation": "data/validation-00000-of-00001.parquet"},
    split="validation[:200]",
)
model.to(device).eval()
probs, top1 = [], 0
with torch.no_grad():
    for row in rows:
        ids = tok.apply_chat_template(row["messages"], tokenize=True, return_dict=True)["input_ids"]
        if len(ids) > 2048:
            continue
        # The last token is <|eot_id|>; the position before it should predict it.
        logits = model(torch.tensor([ids], device=device), logits_to_keep=2).logits[0, 0].float()
        probs.append(logits.softmax(-1)[eot].item())
        top1 += logits.argmax().item() == eot
print(f"<|eot_id|> at answer ends: mean probability {sum(probs) / len(probs):.4f}, top choice in {100 * top1 / len(probs):.0f}%")
