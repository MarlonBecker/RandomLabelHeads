import os
import torch.utils.data as data
import pandas as pd
import numpy as np
import argparse

from transformers import AutoTokenizer
import pickle, json
from typing import List, Optional

## Dataset crafted from Yahoo Answers, downloaded from https://www.kaggle.com/datasets/soumikrakshit/yahoo-answers-dataset
## This class provides access to Yahoo Answers in CSV format
class YahooAnswersCSV(data.Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__()
        from utility.args import Args

        self.test_filename = "test.csv"
        self.train_filename = "train.csv"
        self.class_file_name = "classes.txt"
        self.train=kwargs['train'] if 'train' in kwargs else True

        # Initialize classes (question categories)
        self.classes = pd.read_csv(os.path.join(Args.dataDir, self.class_file_name), header=None, names=["category"])
        self.classes.index = np.arange(1, len(self.classes) + 1)

        if not os.path.exists(Args.dataDir):
            raise RuntimeError(f"Data directory {Args.dataDir} for dataset {self.__class__.__name__} not found.")
        if not os.path.exists(os.path.join(Args.dataDir, self.train_filename)):
            raise RuntimeError(f"Data file {self.train_filename} for dataset {self.__class__.__name__} in {Args.dataDir} not found.")
        if not os.path.exists(os.path.join(Args.dataDir, self.test_filename)):
            raise RuntimeError(f"Data file {self.test_filename} for dataset {self.__class__.__name__} in {Args.dataDir} not found.")

        # Get actual data: 'question_title + question_body + answer' for each sample (we could also omit the answer)
        data = pd.read_csv(os.path.join(args.datadir, train_filename if split == 'train' else test_filename), header=None, names=["class", "question_title", "question_body", "answer"])
        data = data.dropna(axis=0, subset=["question_title", "question_body", "answer"], how="all")

        self.sequences = [ [str(title), str(body), str(answer)] for title, body, answer in zip(data["question_title"], data["question_body"], data["answer"]) ]
        self.targets = [int(label)-1 for label in data["class"]]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return [self.sequences[idx], self.targets[idx]]

## The following code is standalone to process input data _once before train_ for efficiency
def generate_tokens_and_save_from_csv(args):
    for split in ['train', 'test']:
        test_filename = "test.csv"
        train_filename = "train.csv"
        ## Category (class) names
        #class_file_name = "classes.txt"

        # Initialize classes (question categories as text)
        #classes = pd.read_csv(os.path.join(args.datadir, class_file_name), header=None, names=["category"])
        #classes.index = np.arange(1, len(classes) + 1)

        # Get actual data: 'question_title + question_body + answer' for each sample (we could also omit the answer)
        data = pd.read_csv(os.path.join(args.datadir, train_filename if split == 'train' else test_filename), header=None, names=["class", "question_title", "question_body", "answer"])
        data = data.dropna(axis=0, subset=["question_title", "question_body", "answer"], how="all")

        sequences = [ [str(title), str(body), str(answer)] for title, body, answer in zip(data["question_title"], data["question_body"], data["answer"]) ]
        targets = [int(label)-1 for label in data["class"]]
        X, y, label2id = get_roberta_arrays_from_pairs(sequences, targets, args.model_name, args.max_length)

        print("Will save:",
              f"input_ids {X[0].shape}, attention_mask {X[1].shape}",
              f"labels {y.shape}")

        out_X = f"{args.model_name}_{args.max_length}.input_tokens.{split}.pkl"
        out_y = f"{args.model_name}.labels.{split}.pkl"

        # Save pickles
        with open(out_X, "wb") as f:
            pickle.dump(X, f, protocol=pickle.DEFAULT_PROTOCOL)
        with open(out_y, "wb") as f:
            pickle.dump(y, f, protocol=pickle.DEFAULT_PROTOCOL)
        if label2id is not None:
            out_labels2ids = f"labels2ids.pkl"
            with open(out_labels2ids, "w", encoding="utf-8") as f:
                json.dump(label2id, f, ensure_ascii=False, indent=2)


def build_label_map(labels: List[str]):
    uniq = sorted(set(labels))
    return {lab: i for i, lab in enumerate(uniq)}

def get_roberta_arrays_from_pairs(
    pairs: List[str],
    labels: List,
    model_name: str = "roberta-base",
    max_length: int = 256,
    ):

    tok = AutoTokenizer.from_pretrained(model_name)

    ids_list, mask_list = [], []

    overflow=0
    for i in range(len(pairs)):
        enc = tok(pairs[i][0], pairs[i][1], padding='max_length', truncation=True, max_length=max_length, return_attention_mask=True, return_overflowing_tokens=True, add_special_tokens=True)
        ids_list.append(np.array(enc["input_ids"][0], dtype=np.int64))
        mask_list.append(np.array(enc["attention_mask"][0], dtype=np.int64))
        if np.array(enc["input_ids"]).shape[0] > 1 : # Overflow tokens are returned here
            overflow+=1
    print(f"Overflows: {overflow}.")

    input_ids = np.vstack(ids_list)
    attention_mask = np.vstack(mask_list)

    label2id = None
    # Are labels strings still?
    if isinstance(labels, str):
        label2id = build_label_map(labels)
        y = np.array([label2id[l] for l in labels], dtype=np.int64)
    else:
        # Already numeric
        y = np.array(labels, dtype=np.int64)

    # Inputs list
    X = [input_ids, attention_mask]
    assert len(input_ids) == len(y), f"inputs and labels must have same length, but having inputs {len(input_ids)} and targets {len(y)}"
    assert len(attention_mask) == len(y), f"attention masks and labels (and inputs) must have same length, but having inputs {len(attention_mask)} and targets {len(y)}"

    return X, y, label2id


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', type=str, default='')
    parser.add_argument('--model-name', type=str,  default='roberta-base', choices=['roberta-base', 'roberta-large'])
    parser.add_argument('--max-length', type=int, default=256, choices=[256, 512])

    args = parser.parse_args()
    generate_tokens_and_save_from_csv(args)
