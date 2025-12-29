import argparse
import random
from tqdm import tqdm
import warnings

from student_dataloader import test_data_loader, valid_data_loader, train_data_loader

warnings.filterwarnings('ignore')
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
import gc
from model import *
from kd import *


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


def CE_Loss(pred_outs, logit_t, hidden_s, hidden_t, labels):
    ori_loss = nn.CrossEntropyLoss()
    ori_loss = ori_loss(pred_outs, labels)
    logit_loss = Logit_Loss().cuda()
    logit_loss = logit_loss(pred_outs, logit_t)
    feature_loss = Feature_Loss().cuda()
    feature_loss = feature_loss(hidden_s, hidden_t)
    loss_val = ori_loss + logit_loss + feature_loss
    return loss_val


def model_train(training_epochs, model_t, model_s, train_dataloader, dev_dataloader, test_dataloader,
                optimizer, scheduler, max_grad_norm, scaler, save_path):
    best_dev_fscore = 0
    best_epoch = 0
    model_t.eval()
    for epoch in tqdm(range(training_epochs)):
        model_s.train()
        for i_batch, data in enumerate(train_dataloader):
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                """Prediction"""
                batch_input_tokens, batch_attention_masks, sentiments, images = data
                batch_input_tokens, batch_attention_masks, sentiments, images = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda(), images.cuda()
                hidden_s, logit_s = model_s(images)
                hidden_t, logit_t = model_t(batch_input_tokens, batch_attention_masks)
                loss_val = CE_Loss(logit_s, logit_t, hidden_s, hidden_t, sentiments)
            scaler.scale(loss_val).backward()
            torch.nn.utils.clip_grad_norm_(model_s.parameters(),
                                           max_grad_norm)
            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

        model_s.eval()
        dev_pred_list, dev_label_list = evaluation(model_s, dev_dataloader)
        dev_pre, dev_rec, dev_fbeta, _ = precision_recall_fscore_support(dev_label_list, dev_pred_list,
                                                                         average='weighted')
        dev_acc = accuracy_score(dev_label_list, dev_pred_list)
        print(f"dev_acc: {dev_acc}")
        print(f"dev_precision: {dev_pre}")
        print(f"dev_recall: {dev_rec}")
        print(f"dev_score: {dev_fbeta}")
        model_s.eval()
        test_pred_list, test_label_list = evaluation(model_s, test_dataloader)
        test_pre, test_rec, test_fbeta, _ = precision_recall_fscore_support(test_label_list, test_pred_list,
                                                                            average='weighted')
        test_acc = accuracy_score(test_label_list, test_pred_list)
        print(f"test_acc:{test_acc}")
        print(f"test_precision: {test_pre}")
        print(f"test_racall: {test_rec}")
        print(f"test_score: {test_fbeta}")
        if dev_fbeta > best_dev_fscore:
            best_dev_fscore = test_fbeta
            best_epoch = epoch
            _SaveModel(model_s, save_path)


def evaluation(model_s, dataloader):
    model_s.eval()
    label_list = []
    pred_list = []
    with torch.no_grad():
        for i_batch, data in enumerate(dataloader):
            """ visual preds"""
            batch_input_tokens, batch_attention_masks, sentiments, images = data
            batch_input_tokens, batch_attention_masks, sentiments, images = batch_input_tokens.cuda(), batch_attention_masks.cuda(), sentiments.cuda(), images.cuda()
            hidden_s, logit_s = model_s(images)
            pred_label = logit_s.argmax(1).detach().cpu().numpy()
            true_label = sentiments.detach().cpu().numpy()
            pred_list.extend(pred_label)
            label_list.extend(true_label)
    return pred_list, label_list


def _SaveModel(model, path):
    if not os.path.exists(path):
        os.makedirs(path)
    torch.save(model.state_dict(), os.path.join(path, 'total_student.bin'))


def main(args):
    seed_everything(args.seed)
    text_model = "roberta-large"
    teacher_model = "vit-base-patch16-224"
    save_video = os.path.join('./save_model')
    if not os.path.exists(save_video):
        os.makedirs(save_video)
    clsNum = 3
    model_t = Teacher_model(text_model, clsNum)
    model_t.load_state_dict(torch.load('./save_model/teacher.bin'))
    for para in model_t.parameters():
        para.requires_grad = False
    model_t = model_t.cuda()
    model_t.eval()
    video_s = Student_model(teacher_model, clsNum)
    video_s = video_s.cuda()
    video_s.eval()
    train_annotation_file_path = "10-flod-1/train.json"
    valid_annotation_file_path = "10-flod-1/dev.json"
    test_annotation_file_path = "10-flod-1/test.json"

    train_dataset = train_data_loader(list_file=train_annotation_file_path, tokenizer=model_t.tokenizer, processer=video_s.processer)
    labels = []
    for i, sample in enumerate(train_dataset):
        labels.append(sample[-2])
    labels = np.array(labels)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    weights = torch.tensor(sample_weights, dtype=torch.float)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              collate_fn=train_dataset.collate_fn)
    dev_dataset = valid_data_loader(list_file=valid_annotation_file_path, tokenizer=model_t.tokenizer, processer=video_s.processer)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=dev_dataset.collate_fn)

    test_dataset = test_data_loader(list_file=test_annotation_file_path, tokenizer=model_t.tokenizer, processer=video_s.processer)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                             collate_fn=test_dataset.collate_fn)
    training_epochs = args.epochs
    max_grad_norm = 10
    lr = args.learning_rate
    num_training_steps = len(train_dataset) * training_epochs
    num_warmup_steps = len(train_dataset)
    optimizer_video = torch.optim.AdamW(video_s.parameters(), lr=lr)
    scheduler_video = get_linear_schedule_with_warmup(optimizer_video, num_warmup_steps=num_warmup_steps,
                                                      num_training_steps=num_training_steps)
    scaler = torch.cuda.amp.GradScaler()
    model_train(training_epochs, model_t, video_s, train_loader, dev_loader, test_loader, optimizer_video,
                scheduler_video, max_grad_norm, scaler, save_video)


if __name__ == "__main__":
    gc.collect()
    torch.cuda.empty_cache()
    args = parse_args()
    main(args)
