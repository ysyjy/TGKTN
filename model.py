import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os, sys
import math
import pandas as pd
from transformers import RobertaTokenizer, RobertaModel
from transformers import ViTForImageClassification, ViTFeatureExtractor


class FFG(nn.Module):
    def __init__(self, clsNum, hidden_size, beta_shift, dropout_prob):
        super(FFG, self).__init__()

        self.TEXT_DIM = 768
        self.VISUAL_DIM = 768
        self.W_tv = nn.Linear(self.VISUAL_DIM + self.TEXT_DIM, self.TEXT_DIM)
        self.W_vt = nn.Linear(self.VISUAL_DIM + self.TEXT_DIM, self.VISUAL_DIM)
        self.W_v = nn.Linear(self.VISUAL_DIM, self.TEXT_DIM)
        self.W_t = nn.Linear(self.TEXT_DIM, self.VISUAL_DIM)
        self.beta_shift = beta_shift
        self.LayerNorm = nn.LayerNorm(hidden_size*2)
        self.dropout = nn.Dropout(dropout_prob)

        self.W_tv_cross = nn.Linear(self.VISUAL_DIM + self.TEXT_DIM, self.TEXT_DIM)
        self.W_vt_cross = nn.Linear(self.VISUAL_DIM + self.TEXT_DIM, self.VISUAL_DIM)
        self.W_v_cross = nn.Linear(self.VISUAL_DIM, self.TEXT_DIM)
        self.W_t_cross = nn.Linear(self.TEXT_DIM, self.VISUAL_DIM)
        self.LayerNorm_cross = nn.LayerNorm(hidden_size*2)
        self.dropout_cross = nn.Dropout(dropout_prob)
        """Logit"""
        self.W = nn.Linear(self.TEXT_DIM + self.VISUAL_DIM, clsNum)
        self.W_cross = nn.Linear(self.TEXT_DIM + self.VISUAL_DIM, clsNum)

    def forward(self, text_embedding, visual_embedding):
        v_embedd = self.dropout(visual_embedding)
        weight_v = F.relu(self.W_vt(torch.cat((v_embedd, text_embedding), dim=-1)))
        h_v = weight_v * self.W_v(v_embedd)
        h_v_intra = visual_embedding + h_v
        t_embedd = self.dropout(text_embedding)
        weight_t = F.relu(self.W_tv(torch.cat((t_embedd, visual_embedding), dim=-1)))
        h_t = weight_t * self.W_t(t_embedd)
        h_t_intra = text_embedding + h_t
        embedding_output_intra = self.dropout(
            self.LayerNorm(torch.cat((h_v_intra, h_t_intra), dim=-1))
        )
        v_embedd_cross = self.dropout_cross(visual_embedding)
        weight_v_cross = F.relu(self.W_vt_cross(torch.cat((v_embedd_cross, text_embedding), dim=-1)))
        h_v_cross = weight_v_cross * self.W_v_cross(v_embedd_cross)
        h_t_inter = text_embedding + h_v_cross
        t_embedd_cross = self.dropout(text_embedding)
        weight_t_cross = F.relu(self.W_tv_cross(torch.cat((t_embedd_cross, visual_embedding), dim=-1)))
        h_t_cross = weight_t_cross * self.W_t_cross(t_embedd_cross)
        h_v_inter = visual_embedding + h_t_cross
        embedding_output_inter = self.dropout(
            self.LayerNorm(torch.cat((h_t_inter, h_v_inter), dim=-1))
        )
        logits = self.W(torch.cat((embedding_output_inter, embedding_output_intra), dim=-1))
        return logits


class Teacher_model(nn.Module):
    def __init__(self, text_model, clsNum):
        super(Teacher_model, self).__init__()
        """ text teacher """
        tmodel_path = "roberta-large"
        if text_model == 'roberta-large':
            self.text_model = RobertaModel.from_pretrained(tmodel_path)
            self.tokenizer = RobertaTokenizer.from_pretrained(tmodel_path)
        self.text_hiddenDim = self.text_model.config.hidden_size
        """pred the sentiment"""
        self.W = nn.Linear(self.text_hiddenDim, 768)
        self.classifier = nn.Linear(768, clsNum)

    def forward(self, batch_input_tokens, attention_masks):
        batch_context_output = self.text_model(batch_input_tokens, attention_masks).last_hidden_state[:, 0, :]
        batch_last_hidden = self.W(batch_context_output)
        context_logit = self.classifier(batch_last_hidden)
        return batch_last_hidden, context_logit


class Student_model(nn.Module):
    def __init__(self, Student_model, clsNum):
        super(Student_model, self).__init__()
        """ visual student """
        self.model = ViTForImageClassification.from_pretrained(Student_model, output_hidden_states=True)
        self.processer = ViTFeatureExtractor.from_pretrained(Student_model)
        self.hiddenDim = self.model.config.hidden_size
        """pred the sentiments"""
        self.W = nn.Linear(self.hiddenDim, 768)
        self.classifier = nn.Linear(768, clsNum)
        self.layernorm = nn.LayerNorm(768)

    def forward(self, batch_input):
        batch_video_output = self.model(batch_input).hidden_states[-1][:, 0, :]
        batch_video_output = self.layernorm(batch_video_output)
        batch_last_hidden = self.W(batch_video_output)
        video_logit = self.classifier(batch_last_hidden)
        return batch_last_hidden, video_logit