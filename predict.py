import torch
import re

from metrics import get_metrics


def predict(net, msgs, tokenizer):
    tokenizer.padding_side = "left"

    inputs = tokenizer(
        msgs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False,
    ).to(net.device)

    outputs = net.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=15,
        do_sample=False,
    )
    decode_outputs = []

    for output in outputs:
        output = output[inputs["input_ids"].shape[1] :]
        decode_outputs.append(tokenizer.decode(output, skip_special_tokens=True))

    return decode_outputs


def extract_emotion(preds, target_labels):
    val_preds = []

    pattern = r"\b(anger|joy|optimism|sadness)\b"

    for pred in preds:
        match = re.search(pattern, pred.lower())
        val_preds.append(target_labels[match[0]] if match is not None else -1)

    return val_preds


def test(net, test_loader, target_labels, tokenizer):
    net.eval()

    test_pred = []
    test_labels = []

    for _, test_batch in enumerate(test_loader):
        sample, label = test_batch["messages"], test_batch["label"]

        with torch.inference_mode():
            preds = predict(net, sample, tokenizer)
        preds = extract_emotion(preds, target_labels)

        print(preds, label)

        test_pred.extend(preds)
        test_labels.extend(label.tolist())

    print("\nTest metrics:")
    get_metrics(test_labels, test_pred, target_labels.keys())
