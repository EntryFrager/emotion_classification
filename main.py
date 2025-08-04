import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, logging

from analysis_data import EmotionDataset
from predict import test

logging.set_verbosity_error()

target_labels = {"anger": 0, "joy": 1, "optimism": 2, "sadness": 3}

system_msg = (
    "You are a strict classification machine, not a conversational agent."
    "You must classify the single tweet into exactly one of the following four emotions:"
    "- anger"
    "- joy"
    "- sadness"
    "- optimism"
    "Output ONLY the name of the emotion. One word. Lowercase. "
    'Output exactly one word. It must be either "anger", "joy", "sadness", or "optimism".'
    "Do not repeat or quote the text that is given to you."
)

batch_size = 32

dataset = EmotionDataset("cardiffnlp/tweet_eval", "emotion", system_msg)
train_dataset, val_dataset, test_dataset = dataset.get_dataset()

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size)

net = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

test(net, test_loader, tokenizer, system_msg, target_labels)
