import torch
from datasets import Dataset
from torch.utils.data import SequentialSampler

from llmcompressor.args import DatasetArguments
from llmcompressor.datasets.utils import format_calibration_data


def test_default_sampler_keeps_native_length_order():
    dataset = Dataset.from_dict({"input_ids": [[1], [1, 2, 3], [1, 2]]})
    args = DatasetArguments(shuffle_calibration_samples=False)
    loader = format_calibration_data(args, dataset, processor=None)
    assert [batch["input_ids"].shape[-1] for batch in loader] == [3, 2, 1]


def test_explicit_sampler_keeps_raw_samples_and_lazy_collation():
    records = ["longer", "a", "tail"]
    calls = []

    def collate(batch):
        calls.append(batch[0])
        return {"input_ids": torch.tensor([[ord(char) for char in batch[0]]])}

    args = DatasetArguments(data_collator=collate)
    sampler = SequentialSampler(records)
    loader = format_calibration_data(args, records, processor=None, sampler=sampler)
    assert loader.sampler is sampler
    assert calls == []
    for _ in range(2):
        batches = list(loader)
        assert [batch["input_ids"].shape for batch in batches] == [
            (1, 6),
            (1, 1),
            (1, 4),
        ]
    assert calls == records * 2
