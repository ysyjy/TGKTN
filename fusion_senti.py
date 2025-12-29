import argparse
import random
from tqdm import tqdm
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from torch.utils.data import DataLoader
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from transformers import get_linear_schedule_with_warmup
import gc
from model import *
from teacher_dataloader import *


def parse_args():
    parser = argparse.ArgumentParser(description='Process some arguments')
    parser.add_argument('--epochs', default=40, type=int, help='epoch for training.')
    parser.add_argument('--learning_rate', default=1e-5, type=float, help='learning rate for training.')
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


def model_train(training_epochs, model_t, student, fusion, train_dataloader, dev_dataloader, test_dataloader,
                optimizer, scheduler, max_grad_norm, scaler, save_path):
    best_dev_fscore, best_test_fscore = 0, 0
    best_epoch = 0
    for epoch in tqdm(range(training_epochs)):
        fusion.train()
        for i_batch, data in enumerate(train_dataloader):
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                batch_input_tokens, batch_attention_masks, sentiments, images = data
                batch_input_tokens, batch_attention_masks, sentiments, images = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda(), images.cuda()

                text_hidden, test_logits = model_t(batch_input_tokens, batch_attention_masks)
                video_hidden, video_logits = student(images)
                pred_logits = fusion(text_hidden, video_hidden, test_logits, video_logits)
                loss_val = CELoss(pred_logits, sentiments)
            scaler.scale(loss_val).backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scheduler.step()
            scaler.update()
        fusion.eval()
        dev_pred_list, dev_label_list = evaluation(model_t, student, fusion, dev_dataloader)
        dev_pre, dev_rec, dev_fbeta, _ = precision_recall_fscore_support(dev_label_list, dev_pred_list,
                                                                         average='weighted')
        dev_acc = accuracy_score(dev_label_list, dev_pred_list)
        print(f"dev_acc: {dev_acc}")
        print(f"dev_precision: {dev_pre}")
        print(f"dev_recall: {dev_rec}")
        print(f"dev_score: {dev_fbeta}")
        if dev_fbeta > best_dev_fscore:
            best_dev_fscore = dev_fbeta
            best_epoch = epoch
            _SaveModel(fusion, save_path)
            fusion.eval()
            test_pred_list, test_label_list = evaluation(model_t, student, fusion, test_dataloader)
            test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                                average='weighted')
            test_acc = accuracy_score(test_label_list, test_pred_list)
            print(f"test_acc:{test_acc}")
            print(f"test_precision: {test_pre}")
            print(f"test_racall: {test_rec}")
            print(f"test_score: {test_fbeta}")


def evaluation(model_t, student, fusion, dataloader):
    fusion.eval()
    label_list = []
    pred_list = []
    with torch.no_grad():
        for i_batch, data in enumerate(dataloader):
            batch_input_tokens, batch_attention_masks, sentiments, images = data
            batch_input_tokens, batch_attention_masks, sentiments, images = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda(), images.cuda()
            text_hidden, test_logits = model_t(batch_input_tokens, batch_attention_masks)
            video_hidden, video_logits = student(images)
            pred_logits = fusion(text_hidden, video_hidden, test_logits, video_logits)
            pred_label = pred_logits.argmax(1).detach().cpu().numpy()
            true_label = sentiments.detach().cpu().numpy()
            pred_list.extend(pred_label)
            label_list.extend(true_label)

    return pred_list, label_list


def _SaveModel(model, path):
    if not os.path.exists(path):
        os.makedirs(path)
    torch.save(model.state_dict(), os.path.join(path, 'total_fusion.bin'))


def main(args):
    seed_everything(args.seed)
    text_model = "roberta-large"
    video_model = "vit-base-patch16-224"
    save_path = os.path.join('./save_model')
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    clsNum = 3
    model_t = Teacher_model(text_model, clsNum)
    model_t.load_state_dict(torch.load('./save_model/teacher.bin'))
    for para in model_t.parameters():
        para.requires_grad = False
    model_t = model_t.cuda()
    model_t.eval()
    student = Student_model(video_model, clsNum)
    student.load_state_dict(
         torch.load('./save_model/total_student.bin'))
    for para in student.parameters():
        para.requires_grad = False
    student = student.cuda()
    student.eval()

    '''fusion'''
    hidden_size, beta_shift, dropout_prob = 768, 1e-1, 0.2
    fusion = FFG(clsNum, hidden_size, beta_shift, dropout_prob)
    fusion = fusion.cuda()
    fusion.eval()
    train_annotation_file_path = "/10-flod-1/train.json"
    valid_annotation_file_path = "/10-flod-1/dev.json"
    test_annotation_file_path = "/10-flod-1/test.json"
    train_dataset = train_data_loader(list_file=train_annotation_file_path, tokenizer=model_t.tokenizer,
                                      processer=student.processer)
    labels = []
    for i, sample in enumerate(train_dataset):
        labels.append(sample[-2])
    labels = np.array(labels)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              collate_fn=train_dataset.collate_fn)
    dev_dataset = valid_data_loader(list_file=valid_annotation_file_path, tokenizer=model_t.tokenizer,
                                    processer=student.processer)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=dev_dataset.collate_fn)
    test_dataset = test_data_loader(list_file=test_annotation_file_path, tokenizer=model_t.tokenizer,
                                    processer=student.processer)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                             collate_fn=test_dataset.collate_fn)

    training_epochs = args.epochs
    max_grad_norm = 10
    lr = args.learning_rate
    num_training_steps = len(train_dataset) * training_epochs
    num_warmup_steps = len(train_dataset)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=num_training_steps)
    scaler = torch.cuda.amp.GradScaler()

    model_train(training_epochs, model_t, student, fusion, train_loader, dev_loader, test_loader, optimizer,
                scheduler, max_grad_norm, scaler, save_path)


if __name__ == "__main__":
    gc.collect()
    torch.cuda.empty_cache()
    args = parse_args()
    main(args)
