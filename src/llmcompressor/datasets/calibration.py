"""Raw-token and image-message calibration for Hugging Face processors."""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import SequentialSampler

from llmcompressor.args import DatasetArguments
from llmcompressor.datasets.utils import format_calibration_data


def read_raw_calibration(path, limit=None):
    """reference-compatible raw strings, original file order, no chat template."""
    text = path.read_text(encoding="utf-8")
    records = (
        json.loads(text)
        if path.suffix.lower() == ".json"
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if isinstance(records, list):
        records = [
            record.get("inputs_pretokenized", record)
            if isinstance(record, dict)
            else record
            for record in records
        ]
    if (
        not isinstance(records, list)
        or not records
        or any(not isinstance(record, str) or not record.strip() for record in records)
    ):
        raise ValueError("Raw calibration must contain nonempty JSON strings")
    return records if limit is None else records[:limit]


def load_records(path, num_samples, seed):
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {line_number}: expected non-empty messages")
        has_image = False
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValueError(f"Line {line_number}: invalid message content")
            for block in content:
                if block.get("type") == "image":
                    has_image = True
                    image = block.get("image")
                    if not isinstance(image, str) or not image:
                        raise ValueError(f"Line {line_number}: image path is required")
                    if "://" not in image and not image.startswith("data:"):
                        image_path = Path(image)
                        if not image_path.is_absolute():
                            image_path = path.parent / image_path
                        if not image_path.is_file():
                            raise ValueError(f"Missing calibration image: {image_path}")
                        block["image"] = str(image_path.resolve())
                elif block.get("type") != "text":
                    raise ValueError("Use HF text/image content blocks for calibration")
        records.append((messages, has_image, line_number))
    if not records:
        raise ValueError("Calibration JSONL is empty")
    random.Random(seed).shuffle(records)
    records = records[:num_samples]
    modalities = {item[1] for item in records}
    if len(modalities) != 1:
        raise ValueError(
            "Use an all-image or all-text calibration file: mixed forward branches "
            "are not safe with a single sequential trace"
        )
    if modalities == {False}:
        raise ValueError(
            'Messages calibration needs images; set CALIBRATION_FORMAT="raw" for text'
        )
    return records


def make_dataloader(records, processor, max_seq_length):
    tokenizer = getattr(processor, "tokenizer", processor)
    samples = list(enumerate(records, 1))

    def collate(batch):
        line, record = batch[0]
        image = False
        if isinstance(record, str):
            encoded = dict(tokenizer(record, return_tensors="pt", padding=True))
        else:
            messages, image, line = record
            encoded = dict(
                processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=False,
                    truncation=False,
                )
            )
        if encoded["input_ids"].shape[-1] > max_seq_length:
            raise ValueError(
                f"Record {line} exceeds MAX_SEQ_LENGTH; "
                "shorten the sample or adjust image resolution"
            )
        if not all(isinstance(value, torch.Tensor) for value in encoded.values()):
            raise ValueError("Processor must return tensor-only model inputs")
        if image and not {"pixel_values", "image_grid_thw"} <= encoded.keys():
            raise ValueError("Image sample lost pixel_values/image_grid_thw")
        return encoded

    # The collator retains processor batch/image dimensions. Explicit order also
    # avoids native length sorting and processing images ahead of iteration.
    args = DatasetArguments(batch_size=1, data_collator=collate)
    return format_calibration_data(
        args, samples, processor, sampler=SequentialSampler(samples)
    )


def calibration_dataloader(
    path, processor, *, format="messages", num_samples=256, max_seq_length=4096, seed=42
):
    """Load the recipe's ordered raw strings or shuffled image messages."""
    path = Path(path)
    records = (
        load_records(path, num_samples, seed)
        if format == "messages"
        else read_raw_calibration(path, num_samples)
    )
    return make_dataloader(records, processor, max_seq_length)
