import json
import os.path
import torch
from PIL import Image
from torch.utils import data
import os
from torch.nn.utils.rnn import pad_sequence


def encode(title, tokenizer):
    tokenized_title = tokenizer.tokenize(title)
    ids_title = tokenizer.convert_tokens_to_ids(tokenized_title)
    return [tokenizer.cls_token_id] + ids_title + [tokenizer.sep_token_id]

class TeacherDataset(data.Dataset):
    def __init__(self, list_file, mode, tokenizer):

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
        image = Image.open(self.image_path + id + '.jpg')
        return text, label, image

    def __len__(self):
        return len(self.data)

    def collate_fn(self, batch):
        texts, label, images = zip(*batch)
        padded_texts = pad_sequence([torch.tensor(text) for text in texts], batch_first=True,
                                    padding_value=self.tokenizer.pad_token_id)
        attention_masks = (padded_texts != self.tokenizer.pad_token_id).long()
        sentiments = torch.tensor(label)
        return padded_texts, attention_masks, sentiments, images


def train_data_loader(list_file, tokenizer):
    train_data = TeacherDataset(list_file=list_file, mode='train', tokenizer=tokenizer)
    return train_data


def test_data_loader(list_file, tokenizer):
    test_data = TeacherDataset(list_file=list_file, mode='test', tokenizer=tokenizer)
    return test_data


def valid_data_loader(list_file, tokenizer):
    valid_data = TeacherDataset(list_file=list_file, mode='valid', tokenizer=tokenizer)
    return valid_data

