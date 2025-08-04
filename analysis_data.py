import numpy as np
from torch.utils.data import Dataset, Subset
from datasets import load_dataset, concatenate_datasets


class EmotionDataset(Dataset):
    def __init__(
        self, path, category, tokenizer, system_msg, device, **tokenizer_kwargs
    ):
        self.dataset = load_dataset(path, category)
        self.system_msg = system_msg

        self.train_idx = range(0, len(self.dataset["train"]))
        self.val_idx = range(
            len(self.dataset["train"]),
            len(self.dataset["train"]) + len(self.dataset["val"]),
        )
        self.test_idx = range(
            len(self.dataset["train"]) + len(self.dataset["val"]),
            len(self.dataset["train"])
            + len(self.dataset["val"])
            + len(self.dataset["test"]),
        )

        self.dataset = concatenate_datasets(
            self.dataset["train"], self.dataset["val"], self.dataset["test"]
        )

        self.text = self.dataset["text"]
        self.label = self.dataset["label"]

        self.tokenizer = tokenizer
        self.tokenizer_kwargs = tokenizer_kwargs

        self.device = device

    def get_dataset(self):
        train = Subset(self, self.train_idx)
        val = Subset(self, self.val_idx)
        test = Subset(self, self.test_idx)

        return train, val, test

    def __getitem__(self, idx):
        msg = [
            {"role": "system", "content": self.system_msg},
            {"role": "user", "content": self.text[idx]},
        ]

        msg = self.tokenizer.apply_chat_template(msg, **self.tokenizer_kwargs).to(
            self.device
        )

        sample = [
            msg,
            self.label[idx],
        ]

        return sample

    def __len__(self):
        return len(self.dataset)
