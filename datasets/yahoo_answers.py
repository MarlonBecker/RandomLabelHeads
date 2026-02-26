import os
import torch
import torch.utils.data as data
import pickle
from utility.args import Args

## This class provides access to Yahoo Answers from pickled lists which contain input tokens + attention masks
class YahooAnswers(data.Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__()
        if kwargs["train"] is not None:
            self.train = kwargs["train"]
        else:
            self.train = True

        input_filename = f"{Args.model}_{Args.robertaMaxTokens}.input_tokens.{'train' if self.train else 'test'}.pkl"
        label_filename = f"labels.{'train' if self.train else 'test'}.pkl"

        X, y = None, None
        file_to_unpickle = os.path.join(Args.dataDir, "yahoo_roberta/", input_filename)
        if not os.path.isfile(file_to_unpickle): raise RuntimeError(f"No input file at {file_to_unpickle}.")
        with open(file_to_unpickle, "rb") as f:
            X = pickle.load(f)
        file_to_unpickle = os.path.join(Args.dataDir, "yahoo_roberta/", label_filename)
        if not os.path.isfile(file_to_unpickle): raise RuntimeError(f"No input file at {file_to_unpickle}.")
        with open(file_to_unpickle, "rb") as f:
            y = pickle.load(f)

        # @TODO: Better make X a dict
        if not len(X[0]) == len(y):
            raise ValueError("X and y must have the same length")
        elif not len(X) == 2:
            raise ValueError("X must have exactly 2 lists as elements")

        self.input_ids = torch.from_numpy(X[0])
        self.attention_mask = torch.from_numpy(X[1])
        self.targets = torch.from_numpy(y)
        self.sequence_pair = torch.hstack((self.input_ids, self.attention_mask))
        self.numClasses = 10

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.sequence_pair[idx], self.targets[idx]
