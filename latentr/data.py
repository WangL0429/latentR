"""Build independent acquisition and answer prompts with aligned training-only teachers."""

from collections import OrderedDict

import torch
from PIL import Image
from transformers import AutoProcessor

from . import zebra as original
from .paths import CFG


def eval_prompt(s):
    return (
        s["question"]
        + "\nOptions:\n"
        + "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(s["options"]))
        + "\nAnswer with the option's letter from the given choices directly."
    )


def image_text(question, image_map):
    refs = {int(x) for x in original.MARK.findall(question)}
    if refs - image_map.keys():
        raise ValueError("Missing problem image for inline reference")
    content, images = [], []

    def add(k):
        content.append({"type": "image"})
        images.append(image_map[k])

    for k in sorted(image_map.keys() - refs):
        add(k)
    end = 0
    for m in original.MARK.finditer(question):
        if m.start() > end:
            content.append({"type": "text", "text": question[end : m.start()]})
        add(int(m[1]))
        end = m.end()
    if question[end:]:
        content.append({"type": "text", "text": question[end:]})
    return content, images


class Dataset:
    def __init__(self, training):
        self.training = training
        self.reader = original.FullCollate(CFG["model"])
        self.proc = None
        self.db = OrderedDict()

    def __call__(self, batch):
        if self.proc is None:
            self.proc = AutoProcessor.from_pretrained(
                CFG["model"],
                local_files_only=True,
                use_fast=False,
                min_pixels=784 if self.training else CFG["min_pixels"],
                max_pixels=1024 * 784 if self.training else CFG["max_pixels"],
            )
        assert len(batch) == 1
        key = batch[0]
        if self.training:
            q, a, im = self.reader.getrow(*key)
            content, images = image_text(q, im)
            question = (
                original.MARK.sub("", q).strip() + "\nGive the final answer directly."
            )
            content.append(
                {"type": "text", "text": "\nGive the final answer directly."}
            )
            budget = max(4, 1024 // max(1, len(images)))
            images = [original.size_for_prompt(v, budget) for v in images]
            thumb = original.thumbnail(list(im.values()))
            targets = self.proc.tokenizer.encode(a, add_special_tokens=False) + [
                self.proc.tokenizer.eos_token_id
            ]
        else:
            row = key
            question = eval_prompt(row)
            with Image.open(row["image"]) as f:
                im = f.convert("RGB")
            images = [im]
            thumb = original.thumbnail([im])
            content = [{"type": "image"}, {"type": "text", "text": question}]
            targets = []
        content.append({"type": "image"})
        acqtext = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        acq = dict(
            self.proc(text=[acqtext], images=images + [thumb], return_tensors="pt")
        )
        # Only shape/positions from this synthetic black block are used. Its embeddings are replaced by Z4.
        answer_content = [{"type": "text", "text": question}, {"type": "image"}]
        answertext = self.proc.apply_chat_template(
            [{"role": "user", "content": answer_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tmp = self.proc(
            text=[answertext],
            images=[Image.new("RGB", (448, 448), "black")],
            return_tensors="pt",
        )
        answer = {
            "ids": tmp["input_ids"],
            "grid": tmp["image_grid_thw"],
            "targets": torch.tensor(targets, dtype=torch.long),
        }
        assert tuple(answer["grid"].shape) == (1, 3)
        result = {"key": key, "acq": acq, "answer": answer}
        return result
