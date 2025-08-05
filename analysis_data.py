from torch.utils.data import Dataset, Subset
from datasets import load_dataset, concatenate_datasets


class EmotionDataset(Dataset):
    def __init__(self, path, category, system_msg, tokenizer):
        self.dataset = load_dataset(path, category)
        self.system_msg = system_msg

        self.train_idx = range(0, len(self.dataset["train"]))
        self.test_idx = range(
            len(self.dataset["train"]),
            len(self.dataset["train"]) + len(self.dataset["test"]),
        )
        self.val_idx = range(
            len(self.dataset["train"]) + len(self.dataset["test"]),
            len(self.dataset["train"])
            + len(self.dataset["test"])
            + len(self.dataset["validation"]),
        )

        self.dataset = concatenate_datasets(
            [self.dataset["train"], self.dataset["test"], self.dataset["validation"]]
        )

        self.text = self.dataset["text"]
        self.label = self.dataset["label"]

        self.tokenizer = tokenizer

    def get_dataset(self):
        train = Subset(self, self.train_idx)
        test = Subset(self, self.test_idx)
        val = Subset(self, self.val_idx)

        return train, test, val

    def __getitem__(self, idx):
        msg = [
            {"role": "system", "content": self.system_msg},
            {"role": "user", "content": self.text[idx]},
        ]

        msg = self.tokenizer.apply_chat_template(
            msg, add_generation_prompt=True, tokenize=False
        )

        sample = {"messages": msg, "label": self.label[idx]}

        return sample

    def __len__(self):
        return len(self.dataset)
