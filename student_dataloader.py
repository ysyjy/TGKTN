import json
import os.path

import pandas as pd
import torch
from PIL import Image
from numpy.random import randint
from torch.utils import data
import glob
import os
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms


def encode(title, tokenizer):
    tokenized_title = tokenizer.tokenize(title)
    ids_title = tokenizer.convert_tokens_to_ids(tokenized_title)
    return [tokenizer.cls_token_id] + ids_title + [tokenizer.sep_token_id]


class imageDataset(data.Dataset):
    def __init__(self, list_file, mode, tokenizer, processer):
        if mode == 'train':
            self.transform = transforms.Compose([
                transforms.Resize(224),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=processer.image_mean, std=processer.image_std)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=processer.image_mean, std=processer.image_std)
            ])
        with open(list_file, 'r') as f:
            self.data = json.load(f)
        self.mode = mode
        self.tokenizer = tokenizer
        if mode == 'valid':
            self.image_path = os.path.join(list_file.replace('dev.json', 'data/'))
        elif mode == 'train':
            self.image_path = os.path.join(list_file.replace('train.json', 'data/'))
        else:
            self.image_path = os.path.join(list_file.replace('test.json', 'data/'))

    def __getitem__(self, index):
        item = self.data[index]
        text = item['text']
        text = encode(text, self.tokenizer)
        label = item['emotion_label']
        id = item['id']
        image = Image.open(self.image_path + id + '.jpg').convert("RGB")
        return text, label, image

    def __len__(self):
        return len(self.data)

    def collate_fn(self, batch):
        texts, label, images = zip(*batch)
        padded_texts = pad_sequence([torch.tensor(text) for text in texts], batch_first=True,
                                    padding_value=self.tokenizer.pad_token_id)
        attention_masks = (padded_texts != self.tokenizer.pad_token_id).long()
        sentiments = torch.tensor(label)
        images = torch.stack([self.transform(image) for image in images])
        return padded_texts, attention_masks, sentiments, images


def train_data_loader(list_file, tokenizer, processer):
    train_data = imageDataset(list_file=list_file, mode='train', tokenizer=tokenizer, processer=processer)
    return train_data


def test_data_loader(list_file, tokenizer, processer):
    test_data = imageDataset(list_file=list_file, mode='test', tokenizer=tokenizer, processer=processer)
    return test_data


def valid_data_loader(list_file, tokenizer, processer):
    valid_data = imageDataset(list_file=list_file, mode='valid', tokenizer=tokenizer, processer=processer)

    return valid_data


