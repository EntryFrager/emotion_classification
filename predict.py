from metrics import get_metrics


def predict(net, tokenizer, msg):
    input = tokenizer.apply_chat_template(
        msg,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    ).to(net.device)

    output = net.generate(input, max_new_tokens=15, do_sample=False)
    output = output[0][input.shape[1] :]
    decode_output = tokenizer.decode(output, skip_special_tokens=True)

    return decode_output


def extract_emotion(preds, target_labels):
    for label, value in target_labels.items():
        if label in preds:
            return value
    return -1


def test(net, test_loader, tokenizer, target_labels):
    net.eval()

    test_pred = []
    test_labels = []

    for _, test_batch in enumerate(test_loader):
        sample, label = test_batch[0], test_batch[1]

        preds = predict(net, tokenizer, sample)
        preds = extract_emotion(preds, target_labels)

        test_pred.append(preds)
        test_labels.append(label)

    print("\nTest metrics:")
    get_metrics(test_labels, test_pred, target_labels.keys())
