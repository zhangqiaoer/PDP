import os
import time
import logging
import math
import copy
import argparse
import numpy as np
import pickle as plk
from glob import glob
from tqdm import tqdm

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

from utils.functions import dict_to_str
from utils.metricsTop import MetricsTop

logger = logging.getLogger('MSA')

class MMPromptModel_1():
    def __init__(self, args):
        assert args.train_mode == 'regression'

        self.args = args
        self.args.tasks = "MTAV"#MTV
        self.metrics = MetricsTop(args.train_mode).getMetics(args.datasetName)

        self.dim_map = {
            'fusion': torch.tensor(args.post_fusion_dim).float(),
            'text': torch.tensor(args.post_text_dim).float(),
            'audio': torch.tensor(args.post_audio_dim).float(),
            'vision': torch.tensor(args.post_video_dim).float(),
        }
        # new labels
        self.label_map = {
            'fusion': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'text': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'audio': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'vision': torch.zeros(args.train_samples, requires_grad=False).to(args.device)
        }

        self.name_map = {
            'M': 'fusion',
            'T': 'text',
            'A': 'audio',
            'V': 'vision'
        }

    def do_train(self, model,  dataloader):#modelBase
        bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        bert_params = list(model.Model.text_model.named_parameters())
        text_params = list(model.Model.text_model2.named_parameters())
        audio_params = list(model.Model.audio_model.named_parameters())
        video_params = list(model.Model.video_model.named_parameters())
        textTrans_params = list(model.Model.trans_l_mem.named_parameters())
        audioTrans_params = list(model.Model.trans_a_mem.named_parameters())
        videoTrans_params = list(model.Model.trans_v_mem.named_parameters())

        bert_params_decay = [p for n, p in bert_params if not any(nd in n for nd in bert_no_decay)]
        bert_params_no_decay = [p for n, p in bert_params if any(nd in n for nd in bert_no_decay)]
        text_params = [p for n, p in text_params]
        audio_params = [p for n, p in audio_params]
        video_params = [p for n, p in video_params]
        model_params_other = [p for n, p in list(model.Model.named_parameters()) if 'text_model' not in n and \
                                'audio_model' not in n and 'video_model' not in n]

        optimizer_grouped_parameters = [
            {'params': bert_params_decay, 'weight_decay': self.args.weight_decay_bert, 'lr': self.args.learning_rate_bert},
            {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate_bert},
            {'params': text_params, 'weight_decay': self.args.weight_decay_text, 'lr': self.args.learning_rate_text},
            {'params': audio_params, 'weight_decay': self.args.weight_decay_audio, 'lr': self.args.learning_rate_audio},
            {'params': video_params, 'weight_decay': self.args.weight_decay_video, 'lr': self.args.learning_rate_video},
            {'params': model_params_other, 'weight_decay': self.args.weight_decay_other, 'lr': self.args.learning_rate_other}
        ]
        optimizer = optim.Adam(optimizer_grouped_parameters)

        saved_labels = {}
        # init labels
        logger.info("Init labels...")
        with tqdm(dataloader['train']) as td:
            for batch_data in td:
                labels_m = batch_data['labels']['M'].view(-1).to(self.args.device)
                indexes = batch_data['index'].view(-1)
                self.init_labels(indexes, labels_m)

        # initilize results
        logger.info("Start training...")
        epochs, best_epoch = 0, 0
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0
        # loop util earlystop
        while True: 
            epochs += 1
            # train
            y_pred = {'M': [], 'T': [], 'A': [], 'V': []}
            y_true = {'M': [], 'T': [], 'A': [], 'V': []}
            losses = []
            #modelBase.eval()
            model.train()
            train_loss = 0.0
            left_epochs = self.args.update_epochs
            ids = []
            with tqdm(dataloader['train']) as td:
                for batch_data in td:
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1

                    vision = batch_data['vision'].to(self.args.device)#(32,500,20)
                    audio = batch_data['audio'].to(self.args.device)#(32,375,5)
                    text = batch_data['text'].to(self.args.device)#(32,3,50)
                    indexes = batch_data['index'].view(-1)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    cur_id = batch_data['id']
                    ids.extend(cur_id)
                    missing_mode = batch_data['missing_mode']
                    #missing_mode = [4 for _ in range(text.size(0))]
                    #missing_mode = 0/3/4

                    if not self.args.need_data_aligned:
                        audio_lengths = batch_data['audio_lengths'].to(self.args.device)
                        vision_lengths = batch_data['vision_lengths'].to(self.args.device)
                    else:
                        audio_lengths, vision_lengths = 0, 0

                    # # forward
                    # with torch.no_grad():  # 禁用梯度计算
                    #     outputBase = modelBase(text, (audio, audio_lengths), (vision, vision_lengths))
                    outputs = model(text, (audio, audio_lengths), (vision, vision_lengths), missing_mode)
                    # store results
                    for m in self.args.tasks:
                        y_pred[m].append(outputs[m].cpu())
                        y_true[m].append(self.label_map[self.name_map[m]][indexes].cpu())
                    
                    # ###2- 加知识蒸馏的对比学习
                    # teacher_fusion_h = outputBase['Feature_f']#(B,128)
                    # student_fusion_h = outputs['Feature_f']#(B,128)
                    # loss_slcd = self.sample_level_contrastive_distillation_loss(teacher_fusion_h, student_fusion_h, self.args.distance_boundary)
                    
                    # ###3-加关系抽取的对比学习
                    # loss_rdl = self.relation_distillation_loss(teacher_fusion_h, student_fusion_h, \
                    #                                            self.label_map[self.name_map['M']][indexes], \
                    #                                            self.args.num_intervals)

                    # compute loss
                    loss = 0.0
                    for m in self.args.tasks:
                        loss += self.weighted_loss(outputs[m], self.label_map[self.name_map[m]][indexes], \
                                                    indexes=indexes, mode=self.name_map[m])
                    #loss = loss + self.args.sample_loss_factor * loss_slcd + self.args.relation_loss_factor * loss_rdl
                    # backward
                    loss.backward()
                    train_loss += loss.item()
                   
                    if not left_epochs:
                        # update
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    # update
                    optimizer.step()

            train_loss = train_loss / len(dataloader['train'])
            logger.info("TRAIN-(%s) (%d/%d/%d)>> loss: %.4f " % (self.args.promptModelName, \
                        epochs-best_epoch, epochs, self.args.cur_time, train_loss))
            for m in self.args.tasks:
                pred, true = torch.cat(y_pred[m]), torch.cat(y_true[m])
                train_results = self.metrics(pred, true)
                logger.info('%s: >> ' %(m) + dict_to_str(train_results))
            # validation
            val_results = self.do_test(model, dataloader['valid'], mode="VAL")
            cur_valid = val_results[self.args.KeyEval]
            # save best model
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                # save model
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                if self.args.save_labels:
                    with open(os.path.join(self.args.res_save_dir, f'{self.args.promptModelName}-{self.args.datasetName}-labels.pkl'), 'wb') as df:
                        plk.dump(saved_labels, df, protocol=4)
                return

    def do_test(self, model, dataloader, mode="VAL"):
        model.eval()
        y_pred = {'M': [], 'T': [], 'A': [], 'V': []}
        y_true = {'M': [], 'T': [], 'A': [], 'V': []}
        eval_loss = 0.0
        # criterion = nn.L1Loss()
        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    missing_mode = batch_data['missing_mode']
                    if not self.args.need_data_aligned:
                        audio_lengths = batch_data['audio_lengths'].to(self.args.device)
                        vision_lengths = batch_data['vision_lengths'].to(self.args.device)
                    else:
                        audio_lengths, vision_lengths = 0, 0

                    labels_m = batch_data['labels']['M'].to(self.args.device).view(-1)
                    outputs = model(text, (audio, audio_lengths), (vision, vision_lengths),missing_mode)
                    loss = self.weighted_loss(outputs['M'], labels_m)
                    eval_loss += loss.item()
                    y_pred['M'].append(outputs['M'].cpu())
                    y_true['M'].append(labels_m.cpu())
        eval_loss = eval_loss / len(dataloader)
        logger.info(mode+"-(%s)" % self.args.promptModelName + " >> loss: %.4f " % eval_loss)
        pred, true = torch.cat(y_pred['M']), torch.cat(y_true['M'])
        eval_results = self.metrics(pred, true)
        logger.info('M: >> ' + dict_to_str(eval_results))
        eval_results['Loss'] = eval_loss
        return eval_results
    
    def weighted_loss(self, y_pred, y_true, indexes=None, mode='fusion'):
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)
        if mode == 'fusion':
            weighted = torch.ones_like(y_pred)
        else:
            weighted = torch.tanh(torch.abs(self.label_map[mode][indexes] - self.label_map['fusion'][indexes]))
        loss = torch.mean(weighted * torch.abs(y_pred - y_true))
        return loss
    
    def init_labels(self, indexes, m_labels):
        self.label_map['fusion'][indexes] = m_labels
        self.label_map['text'][indexes] = m_labels
        self.label_map['audio'][indexes] = m_labels
        self.label_map['vision'][indexes] = m_labels
    
    ### 样本级对比蒸馏损失, eta预定义的距离边界
    def sample_level_contrastive_distillation_loss(self, teacher_representations, student_representations, eta=0.5):
        assert student_representations.shape == teacher_representations.shape, \
            "Student and teacher representations must have the same shape."
        N = student_representations.size(0)
        loss = 0.0
        
        for i in range(N):
           # Positive pair: distance between the same sample in student and teacher networks
           pos_distance = torch.norm(student_representations[i] - teacher_representations[i], p=2) ** 2
           loss += pos_distance
           # Negative pairs: distance between current student sample and other teacher samples
           for j in range(N):
               if i != j:
                neg_distance = torch.norm(student_representations[i] - teacher_representations[j], p=2)
                margin_loss = torch.clamp(eta - neg_distance, min=0) ** 2
                loss += margin_loss
        # Normalize by the total number of pairs
        total_pairs = N * (N - 1)
        loss = loss / total_pairs
        return loss

    ### 关系抽取蒸馏损失
    def relation_distillation_loss(self, teacher_features, student_features, labels,  num_intervals): 
        """
          Args:
          teacher_features (torch.Tensor): Teacher model feature embeddings (N x D).
          student_features (torch.Tensor): Student model feature embeddings (N x D).
          targets (torch.Tensor): Continuous regression labels (N,).
          num_intervals (int): Number of intervals to divide the target range.
    
          Returns:
          torch.Tensor: Final CPD loss.
        """
        labels = labels.view(-1)
        # Compute interval prototypes for teacher and student
        teacher_prototypes = self.compute_interval_prototypes(teacher_features, labels, num_intervals)
        student_prototypes = self.compute_interval_prototypes(student_features, labels, num_intervals)
    
        # Compute similarity matrices for teacher and student
        teacher_similarity_matrix = self.compute_similarity_matrix(teacher_features, teacher_prototypes)
        student_similarity_matrix = self.compute_similarity_matrix(student_features, student_prototypes)
    
        # Compute squared Euclidean distance between similarity matrices
        loss = F.mse_loss(teacher_similarity_matrix, student_similarity_matrix)
        return loss

    def compute_interval_prototypes(self, features, labels, num_intervals):
    
        # Define interval boundaries
        min_target, max_target = -3, 3 # labels.min(), labels.max()
        interval_boundaries = torch.linspace(min_target, max_target, steps=num_intervals + 1)
    
         # Initialize prototypes
        prototypes = torch.zeros((num_intervals, features.size(1)), device=features.device)
    
        for i in range(num_intervals):
           # Mask for samples within the interval
           in_interval = (labels >= interval_boundaries[i]) & (labels < interval_boundaries[i + 1])
           if in_interval.sum() > 0:
              # Compute mean of features for the interval
               prototypes[i] = features[in_interval].mean(dim=0)
        return prototypes
       
    def compute_similarity_matrix(self, features, prototypes):
        # Normalize features and prototypes for cosine similarity
        normalized_features = F.normalize(features, p=2, dim=1)
        normalized_prototypes = F.normalize(prototypes, p=2, dim=1)
    
        # Compute similarity matrix (N x num_intervals)
        similarity_matrix = torch.matmul(normalized_features, normalized_prototypes.T)#(N,6)
        return similarity_matrix