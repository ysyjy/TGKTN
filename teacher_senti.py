import os
import pandas as pd
import numpy as np
import argparse
import random
from tqdm import tqdm
import warnings
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from teacher_dataloader import train_data_loader, test_data_loader, valid_data_loader
warnings.filterwarnings('ignore')

from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup

import gc
from model import *


def parse_args():
    parser = argparse.ArgumentParser(description='Process some arguments')
    parser.add_argument('--epochs', default=40, type=int, help='epoch for training.')
    parser.add_argument('--learning_rate', default=1e-6, type=float, help='learning rate for training.')
    parser.add_argument('--batch_size', default=32, type=int, help='batch for training.')
    parser.add_argument('--seed', default=42, type=int, help='random seed fix')
    args = parser.parse_args()
    return args


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def CELoss(pred_outs, labels):
    loss = nn.CrossEntropyLoss()
    loss_val = loss(pred_outs, labels)
    return loss_val


def model_train(training_epochs, model, train_dataloader, dev_dataloader, test_dataloader, optimizer, scheduler,
                max_grad_norm, save_path):
    best_dev_fscore = 0
    best_epoch = 0
    for epoch in tqdm(range(training_epochs)):
        model.train()
        for i_batch, data in enumerate(train_dataloader):
            optimizer.zero_grad()
            """Teacher preds"""
            batch_input_tokens, batch_attention_masks, sentiments, images = data
            batch_input_tokens, batch_attention_masks, sentiments = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda()
            last_hidden, pred_logits = model(batch_input_tokens, batch_attention_masks)
            loss_val = CELoss(pred_logits, sentiments)
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        model.eval()
        dev_pred_list, dev_label_list = evaluation(model, dev_dataloader)
        dev_pre, dev_rec, dev_fbeta, _ = precision_recall_fscore_support(dev_label_list, dev_pred_list,
                                                                         average='weighted')
        dev_acc = accuracy_score(dev_label_list, dev_pred_list)
        print(f"dev_acc: {dev_acc}")
        print(f"dev_precision: {dev_pre}")
        print(f"dev_recall: {dev_rec}")
        print(f"dev_score: {dev_fbeta}")

        model.eval()
        test_pred_list, test_label_list = evaluation(model, test_dataloader)
        test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                            average='weighted')
        test_acc = accuracy_score(test_label_list, test_pred_list)
        print(f"test_acc:{test_acc}")
        print(f"test_precision: {test_pre}")
        print(f"test_racall: {test_rec}")
        print(f"test_score: {test_fbeta}")

        if dev_fbeta > best_dev_fscore:
            best_dev_fscore = dev_fbeta
            best_epoch = epoch
            _SaveModel(model, save_path)


def evaluation(model, dataloader):
    model.eval()
    label_list = []
    pred_list = []

    with torch.no_grad():
        for i_batch, data in enumerate(dataloader):
            batch_input_tokens, batch_attention_masks, sentiments, images = data
            batch_input_tokens, batch_attention_masks, sentiments = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda()
            last_hidden, pred_logits = model(batch_input_tokens, batch_attention_masks)
            pred_label = pred_logits.argmax(1).detach().cpu().numpy()
            true_label = sentiments.detach().cpu().numpy()
            pred_list.extend(pred_label)
            label_list.extend(true_label)
    return pred_list, label_list


def _SaveModel(model, path):
    if not os.path.exists(path):
        os.makedirs(path)
    torch.save(model.state_dict(), os.path.join(path, 'teacher.bin'))


def main(args):
    seed_everything(args.seed)
    """Dataset Loading"""
    teacher_model = "roberta-large"
    save_path = os.path.join('./save_model')
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    clsNum = 3
    model = Teacher_model(teacher_model, clsNum)
    model = model.cuda()
    model.eval()
    train_annotation_file_path = "/10-flod-1/train.json"
    valid_annotation_file_path = "/10-flod-1/dev.json"
    test_annotation_file_path = "/10-flod-1/test.json"
    train_dataset = train_data_loader(list_file=train_annotation_file_path, tokenizer=model.tokenizer)
    labels = []
    for i, sample in enumerate(train_dataset):
        labels.append(sample[-2])
    labels = np.array(labels)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    weights = torch.tensor(sample_weights, dtype=torch.float)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              collate_fn=train_dataset.collate_fn)

    dev_dataset = valid_data_loader(list_file=valid_annotation_file_path, tokenizer=model.tokenizer)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=dev_dataset.collate_fn)

    test_dataset = test_data_loader(list_file=test_annotation_file_path, tokenizer=model.tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                             collate_fn=test_dataset.collate_fn)
    training_epochs = args.epochs
    max_grad_norm = 10
    lr = args.learning_rate
    num_training_steps = len(train_dataset) * training_epochs
    num_warmup_steps = len(train_dataset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)  # , eps=1e-06, weight_decay=0.01
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=num_training_steps)
    model_train(training_epochs, model, train_loader, dev_loader, test_loader, optimizer, scheduler, max_grad_norm,
                save_path)


if __name__ == "__main__":
    gc.collect()
    torch.cuda.empty_cache()
    args = parse_args()
    main(args)
