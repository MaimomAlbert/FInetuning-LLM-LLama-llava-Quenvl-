from sklearn.metrics import cohen_kappa_score
import numpy as np
def compute_accuracy(y_true, y_pred):
    """
    Computes accuracy by comparing the true labels with the predicted labels.
    """
    correct_predictions = sum(y_t == y_p for y_t, y_p in zip(y_true, y_pred))
    accuracy = correct_predictions / len(y_true)
    return accuracy

def compute_precision(y_true, y_pred):
    """
    Computes precision by calculating the ratio of true positives to the sum of true and false positives.
    """
    true_positives = sum((y_t == 1 and y_p == 1) for y_t, y_p in zip(y_true, y_pred))
    predicted_positives = sum(y_p == 1 for y_p in y_pred)
    precision = true_positives / predicted_positives if predicted_positives > 0 else 0
    return precision

def compute_recall(y_true, y_pred):
    """
    Computes recall by calculating the ratio of true positives to the sum of true positives and false negatives.
    """
    true_positives = sum((y_t == 1 and y_p == 1) for y_t, y_p in zip(y_true, y_pred))
    actual_positives = sum(y_t == 1 for y_t in y_true)
    recall = true_positives / actual_positives if actual_positives > 0 else 0
    return recall

def compute_f1(precision, recall):
    """
    Computes F1 score as the harmonic mean of precision and recall.
    """
    if precision + recall == 0:
        return 0
    f1_score = 2 * (precision * recall) / (precision + recall)
    return f1_score

def evaluate(y_true, y_pred):
    accuracy = compute_accuracy(y_true, y_pred)
    precision = compute_precision(y_true, y_pred)
    recall = compute_recall(y_true, y_pred)
    f1 = compute_f1(precision, recall)
    # kappa = cohen_kappa_score(y_true, y_pred)


    print("\tAccuracy: ", accuracy, "\n", "\tPrecision: ", precision,"\n", "\tRecall: ", recall, "\n", "\tF1 score: ", f1,"\n")


if __name__ == "__main__":
    import pandas as pd
    df = pd.read_json("/home/gpuuser3/sinngam_albert/llava_experiments/output.json")
    print("### Gemini flash and LLava")
    evaluate(df['gemini-flash-text-label'], df['llava-text-label'])
    print("### gpt 4o mini and Llava")
    evaluate(df['gpt-4o-mini-text-label'], df['llava-text-label'])
    print("### gpt 4o mini and Gemini flash")
    evaluate(df['gpt-4o-mini-text-label'], df['gemini-flash-text-label'])

    print("### Gold Standard and llava")
    evaluate(df['text_sarcasm'], df['llava-text-label'])