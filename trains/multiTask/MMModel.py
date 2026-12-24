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
from torch.cuda.amp import autocast, GradScaler

from utils.functions import dict_to_str
from utils.metricsTop import MetricsTop

logger = logging.getLogger('MSA')

'''
train: sims mosi mosei BaseModel
'''
class MMModel():
    def __init__(self, args):
        # 断言：确保训练模式为“回归”（情感分析任务目标是预测连续情感得分，如MOSI的-3~+3）
        assert args.train_mode == 'regression'

        self.args = args
        self.args.tasks = "M"#MTAV # 训练任务：仅多模态融合预测（可选MTAV，即多模态+单模态预测）
        self.metrics = MetricsTop(args.train_mode).getMetics(args.datasetName)
 
        self.feature_map = {# 1. 特征存储映射：保存训练集中各模态的中间特征（用于后续标签更新与中心计算）
            'fusion': torch.zeros(args.train_samples, args.post_fusion_dim, requires_grad=False).to(args.device),
            'text': torch.zeros(args.train_samples, args.post_text_dim, requires_grad=False).to(args.device),
            'audio': torch.zeros(args.train_samples, args.post_audio_dim, requires_grad=False).to(args.device),
            'vision': torch.zeros(args.train_samples, args.post_video_dim, requires_grad=False).to(args.device),
        }

        self.center_map = {# 2. 特征中心映射：维护各模态“正/负情感”的特征中心（用于动态调整标签，核心设计）
            'fusion': {
                'pos': torch.zeros(args.post_fusion_dim, requires_grad=False).to(args.device),# 多模态融合正情感中心
                'neg': torch.zeros(args.post_fusion_dim, requires_grad=False).to(args.device),# 多模态融合负情感中心
            },
            'text': {
                'pos': torch.zeros(args.post_text_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_text_dim, requires_grad=False).to(args.device),
            },
            'audio': {
                'pos': torch.zeros(args.post_audio_dim, requires_grad=False).to(args.device),# 音频正情感中心
                'neg': torch.zeros(args.post_audio_dim, requires_grad=False).to(args.device),# 音频负情感中心
            },
            'vision': {
                'pos': torch.zeros(args.post_video_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_video_dim, requires_grad=False).to(args.device),
            }
        }

        self.dim_map = {# 3. 模态维度映射：存储各模态特征维度
            'fusion': torch.tensor(args.post_fusion_dim).float(),
            'text': torch.tensor(args.post_text_dim).float(),
            'audio': torch.tensor(args.post_audio_dim).float(),
            'vision': torch.tensor(args.post_video_dim).float(),
        }
        # new labels
        self.label_map = {# 4. 标签映射：存储各模态的动态标签（初始与多模态标签一致，后续随训练更新）
            'fusion': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'text': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'audio': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'vision': torch.zeros(args.train_samples, requires_grad=False).to(args.device)
        }

        self.name_map = {# 5. 模态名称映射：关联模型输出键（M/T/A/V）与内部存储键（fusion/text/audio/vision）
            'M': 'fusion',
            'T': 'text',
            'A': 'audio',
            'V': 'vision'
        }

    def do_train(self, model, dataloader):
        use_amp = getattr(self.args, 'use_amp', True) and self.args.device.type == 'cuda'
        # 1. 定义BERT参数中无需权重衰减的部分（标准Transformer参数配置，避免层归一化/偏置过拟合）
        bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        
        # 提取各模块参数（按预训练模型/自定义模块分组，适配不同学习率与权重衰减）
        bert_params = list(model.Model.text_model.named_parameters())# 文本RoBERTa参数
        wave_params = list(model.Model.data2vec_model.named_parameters()) # 音频Data2Vec参数
        # cross_model_l =  list(model.Model.cross_modal_attn_l.named_parameters())
        # cross_model_a =  list(model.Model.cross_modal_attn_a.named_parameters())
        # cross_model_v =  list(model.Model.cross_modal_attn_v.named_parameters())
        textTrans_params = list(model.Model.trans_l_mem.named_parameters()) # 文本自注意力参数
        audioTrans_params = list(model.Model.trans_a_mem.named_parameters())
        videoTrans_params = list(model.Model.trans_v_mem.named_parameters())# 视觉自注意力参数

       # 2. BERT参数分组：需权重衰减（权重）与无需权重衰减（偏置/层归一化）
        bert_params_decay = [p for n, p in bert_params if p.requires_grad and not any(nd in n for nd in bert_no_decay)]
        bert_params_no_decay = [p for n, p in bert_params if p.requires_grad and any(nd in n for nd in bert_no_decay)]
        wave_params = [p for n, p in wave_params if p.requires_grad]# 其他模块参数：直接提取（音频预训练模型、自注意力层）
        text_params = [p for n, p in textTrans_params if p.requires_grad]
        audio_params = [p for n, p in audioTrans_params if p.requires_grad]
        video_params = [p for n, p in videoTrans_params if p.requires_grad]

        # model_params_other = [p for n, p in list(model.Model.named_parameters()) if 'text_model' not in n and \
        #                         'trans_l_mem' not in n and 'trans_a_mem' not in n and 'trans_v_mem' not in n and \
        #                         'cross_modal_attn_l' not in n and 'cross_modal_attn_a' not in n and 'cross_modal_attn_v' not in n] 
         # 3. 其他参数：排除预训练模型与自注意力层，仅保留自定义模块（如MLP、提示层）
        model_params_other = [p for n, p in list(model.Model.named_parameters()) if 'text_model' not in n and \
                                'trans_l_mem' not in n and 'trans_a_mem' not in n and 'trans_v_mem' not in n and \
                                'data2vec_model' not in n and p.requires_grad ] 
        
         # 4. 优化器参数分组：为不同模块配置不同学习率与权重衰减（参数高效训练核心）
        optimizer_grouped_parameters = [
            {'params': bert_params_decay, 'weight_decay': self.args.weight_decay_bert, 'lr': self.args.learning_rate_bert},# BERT权重：高权重衰减（0.01）+ 低学习率（如1e-5，预训练模型微调常规配置）
            {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate_bert},# BERT偏置/层归一化：无权重衰减 + 低学习率
            {'params': wave_params, 'weight_decay': self.args.weight_decay_wave, 'lr': self.args.learning_rate_wave}, # 音频Data2Vec：中等权重衰减 + 中等学习率（如1e-4，适配音频模态特性）
            {'params': text_params, 'weight_decay': self.args.weight_decay_text, 'lr': self.args.learning_rate_text},# 文本自注意力：低权重衰减 + 中等学习率
            {'params': audio_params, 'weight_decay': self.args.weight_decay_audio, 'lr': self.args.learning_rate_audio},# 音频自注意力：低权重衰减 + 中等学习率
            {'params': video_params, 'weight_decay': self.args.weight_decay_video, 'lr': self.args.learning_rate_video},# 视觉自注意力：低权重衰减 + 中等学习率
            {'params': model_params_other, 'weight_decay': self.args.weight_decay_other, 'lr': self.args.learning_rate_other}# 自定义模块（如提示层、MLP）：低权重衰减 + 高学习率（如1e-3，快速微调）
        ]
        optimizer_grouped_parameters = [g for g in optimizer_grouped_parameters if len(g['params']) > 0]
        optimizer = optim.Adam(optimizer_grouped_parameters)# 初始化Adam优化器（多模态模型常用优化器，自适应学习率）
        scaler = GradScaler(enabled=use_amp)

        saved_labels = {}
        # init labels
        logger.info("Init labels...")
        with tqdm(dataloader['train']) as td:# 遍历训练数据集（tqdm显示进度）
            for batch_data in td:
                ### sims
                # labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                ### mosi mosei
                labels_m = batch_data["targets"].view(-1).to(self.args.device) # 多模态原始标注（形状：[batch_size]）
                indexes = batch_data['index'].view(-1)  # 样本在训练集中的全局索引（用于定位标签存储位置）
                self.init_labels(indexes, labels_m) # 调用init_labels初始化标签：单模态标签=多模态标注
                #假设 “初始时单模态标签与多模态标注一致”，后续通过特征中心动态调整 —— 这是因为训练初期模型未充分学习模态间关联，直接使用标注标签可避免初始偏差，符合 “渐进式优化” 逻辑。

        # initilize results
        logger.info("Start training...")
        epochs, best_epoch = 0, 0# 当前epoch数、最佳epoch数
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'# 确定评估指标的最优方向（Loss越小越好，ACC/F1越大越好）
        best_valid = 1e8 if min_or_max == 'min' else 0 # 初始化最佳验证指标（Loss初始为大值，ACC/F1初始为0）
        # loop util earlystop
        while True: # 循环训练：直到触发早停机制
            epochs += 1# 累加epoch数
            # train
            y_pred = {'M': [], 'T': [], 'A': [], 'V': []}# 模型预测结果（多模态+单模态）
            y_true = {'M': [], 'T': [], 'A': [], 'V': []}# 真实标签（动态更新后的单模态标签）
            losses = []# 批次损失存储
            model.train()# 模型设为训练模式（启用dropout、批量归一化更新）
            if getattr(self.args, 'freeze_pretrained_encoders', False):
                model.Model.text_model.eval()
                model.Model.data2vec_model.eval()
            train_loss = 0.0  # 总训练损失
            left_epochs = self.args.update_epochs # 累积梯度更新步数（可选多批次累积，默认1）
            ids = []# 存储样本ID（用于后续标签追溯）
            with tqdm(dataloader['train']) as td: # 遍历训练批次（tqdm显示进度）#DataLoader 会调用 Dataset 类中的 __getitem__ 方法来获取每个样本。   
                for batch_data in td:# 累积梯度：每update_epochs批次更新一次参数
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()# 重置梯度（避免梯度累积污染）
                    left_epochs -= 1 # 递减剩余累积步数

                     # 1. 加载批次数据（文本、音频、视觉的特征与掩码）
                    text = batch_data["text_tokens"].to(self.args.device)
                    text_mask = batch_data["text_masks"].to(self.args.device)

                    audio = batch_data["audio_inputs"].to(self.args.device)
                    audio_mask = batch_data["audio_masks"].to(self.args.device)

                    vision = batch_data["vision_features"].to(self.args.device)
                    vision_mask = batch_data["vision_masks"].to(self.args.device)

                    indexes = batch_data['index'].view(-1)
                    cur_id = batch_data['id']
                    ids.extend(cur_id)

                    ###sims
                    # labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                    ### mosi mosei加载多模态原始标注
                    labels_m = batch_data["targets"].view(-1).to(self.args.device)

                    # forward模型前向传播（获取多模态+单模态预测结果与中间特征）
                    with autocast(enabled=use_amp):
                        outputs = model(text, text_mask, audio, audio_mask, vision, vision_mask)
                        # compute loss
                        #5. 计算加权损失（核心损失函数，适配动态标签）
                        loss = 0.0
                        for m in self.args.tasks: # 调用weighted_loss：多模态用等权重，单模态用动态权重（基于标签差异）
                            loss += self.weighted_loss(outputs[m], self.label_map[self.name_map[m]][indexes], \
                                                        indexes=indexes, mode=self.name_map[m])
                    # batch_size = text.size(0)
                    # net = nn.DataParallel(model) if batch_size > 7 else model
                    # outputs = net(text, text_mask, audio, audio_mask, vision, vision_mask)
                    # store results
                    for m in self.args.tasks:# 存储预测结果与真实标签（用于epoch末计算训练指标）
                         # 遍历任务（默认仅"M"，多模态融合）
                        y_pred[m].append(outputs[m].detach().cpu()) # 存储预测结果（移至CPU，节省GPU内存）
                        y_true[m].append(self.label_map[self.name_map[m]][indexes].cpu())# 真实标签：使用动态更新后的单模态标签（而非原始标注）

                    # backward
                    scaler.scale(loss).backward()# 6. 反向传播（计算梯度）
                    train_loss += loss.item()# 累加批次损失（用于epoch末计算平均损失）
                    
                    # 注释：备用特征与标签更新（可选，动态调整标签需启用）
                    # # update features：存储中间特征（用于更新中心与标签）
                    # f_fusion = outputs['Feature_f'].detach()  # 多模态融合中间特征（detach：不参与梯度计算）
                    # f_text = outputs['Feature_t'].detach()    # 文本中间特征
                    # f_audio = outputs['Feature_a'].detach()   # 音频中间特征
                    # f_vision = outputs['Feature_v'].detach()  # 视觉中间特征
                    # if epochs > 1:  # 第1个epoch后开始更新标签（确保初始特征中心稳定）
                    #     self.update_labels(f_fusion, f_text, f_audio, f_vision, epochs, indexes, outputs)
                    # # 更新特征存储与特征中心
                    # self.update_features(f_fusion, f_text, f_audio, f_vision, indexes)
                    # self.update_centers()
                    
                    # update parameters
                    if not left_epochs: # 7. 参数更新：累积到指定批次后更新
                        # update
                        scaler.step(optimizer) # 应用梯度更新参数
                        scaler.update()
                        left_epochs = self.args.update_epochs# 重置累积步数
                if not left_epochs: # 确保最后一批次的梯度也被更新
                    # update
                    scaler.step(optimizer)
                    scaler.update()
            train_loss = train_loss / len(dataloader['train'])# 计算epoch平均训练损失
            logger.info("TRAIN-(%s) (%d/%d/%d)>> loss: %.4f " % (self.args.mmBaseModelName, \
                        epochs-best_epoch, epochs, self.args.cur_time, train_loss))
            for m in self.args.tasks:
                pred, true = torch.cat(y_pred[m]), torch.cat(y_true[m]) # 拼接所有批次的预测与真实标签
                train_results = self.metrics(pred, true) # 计算指标
                logger.info('%s: >> ' %(m) + dict_to_str(train_results))# 格式化打印结果
           
           
            # 1. 验证阶段：评估模型在验证集上的泛化能力
            val_results = self.do_test(model, dataloader['valid'], mode="VAL")
            cur_valid = val_results[self.args.KeyEval]
            

            # 2. 保存最佳模型：若当前验证指标优于历史最佳
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter: #更新最佳指标与epoch
                best_valid, best_epoch = cur_valid, epochs
                # save model
                torch.save(model.cpu().state_dict(), self.args.model_save_path)# 保存模型参数
                model.to(self.args.device)# 模型移回GPU，继续训练
            
            # 3. 保存标签（可选，用于分析标签动态变化）
            if self.args.save_labels:
                tmp_save = {k: v.cpu().numpy() for k, v in self.label_map.items()}# 标签转NumPy数组
                tmp_save['ids'] = ids # 关联样本ID
                saved_labels[epochs] = tmp_save # 按epoch存储
           
           # 4. 早停机制：若连续early_stop个epoch无提升，停止训练
            if epochs - best_epoch >= self.args.early_stop:
                if self.args.save_labels:# 保存所有epoch的标签
                    with open(os.path.join(self.args.res_save_dir, f'{self.args.mmBaseModelName}-{self.args.datasetName}-labels.pkl'), 'wb') as df:
                        plk.dump(saved_labels, df, protocol=4)
                return

    #验证 / 测试集评估（无梯度计算）
    def do_test(self, model, dataloader, mode="VAL"):
        use_amp = getattr(self.args, 'use_amp', True) and self.args.device.type == 'cuda'
        model.eval()# 模型设为评估模式（禁用dropout、固定批量归一化）
        y_pred = {'M': [], 'T': [], 'A': [], 'V': []}
        y_true = {'M': [], 'T': [], 'A': [], 'V': []}
        eval_loss = 0.0# 评估阶段总损失
        # criterion = nn.L1Loss()
        with torch.no_grad(): # 禁用梯度计算（加速评估，避免内存占用）
            with tqdm(dataloader) as td:
                for batch_data in td:
                    # 1. 加载批次数据（与训练阶段一致）
                    text = batch_data["text_tokens"].to(self.args.device)
                    text_mask = batch_data["text_masks"].to(self.args.device)

                    audio = batch_data["audio_inputs"].to(self.args.device)
                    audio_mask = batch_data["audio_masks"].to(self.args.device)

                    vision = batch_data["vision_features"].to(self.args.device)
                    vision_mask = batch_data["vision_masks"].to(self.args.device)

                    ###sims
                    # labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                    
                    ### mosi mosei
                    labels_m = batch_data["targets"].view(-1).to(self.args.device)

                    with autocast(enabled=use_amp):
                        outputs = model(text, text_mask, audio, audio_mask, vision, vision_mask)
                    # batch_size = text.size(0)
                    # net = nn.DataParallel(model) if batch_size > 7 else model
                    # outputs = net(text, text_mask, audio, audio_mask, vision, vision_mask)
                    # 4. 计算评估损失（多模态融合损失，用真实标注）
                        loss = self.weighted_loss(outputs['M'], labels_m)
                    eval_loss += loss.item()

                     # 5. 存储多模态预测结果与真实标注（评估阶段仅关注多模态融合性能）
                    y_pred['M'].append(outputs['M'].cpu())
                    y_true['M'].append(labels_m.cpu())
        eval_loss = eval_loss / len(dataloader) # 计算评估阶段平均损失
        logger.info(mode+"-(%s)" % self.args.mmBaseModelName + " >> loss: %.4f " % eval_loss)# 打印评估损失日志
        pred, true = torch.cat(y_pred['M']), torch.cat(y_true['M'])
        eval_results = self.metrics(pred, true) # 拼接预测与真实标签，计算评估指标
        logger.info('M: >> ' + dict_to_str(eval_results))# 打印评估指标日志
        eval_results['Loss'] = eval_loss  # 将损失加入评估结果，返回给训练函数
        return eval_results

    #加权损失计算（损失函数核心）  动态权重
    def weighted_loss(self, y_pred, y_true, indexes=None, mode='fusion'):
        y_pred = y_pred.view(-1)# 展平预测与真实标签（适配批量计算）
        y_true = y_true.view(-1)
        if mode == 'fusion':# 多模态融合损失：等权重（所有样本权重为1）
            weighted = torch.ones_like(y_pred)
        else:# 单模态损失：动态权重（基于单模态标签与多模态标签的差异）
            # 权重计算：tanh(标签差异绝对值)→权重范围[0,1]，差异越大权重越大
            weighted = torch.tanh(torch.abs(self.label_map[mode][indexes] - self.label_map['fusion'][indexes]))
        loss = torch.mean(weighted * torch.abs(y_pred - y_true))# 加权L1损失（情感回归任务常用损失，对异常值鲁棒）
        return loss
    
    #更新特征存储（用于中心计算）
    def update_features(self, f_fusion, f_text, f_audio, f_vision, indexes):
         # 将当前批次的中间特征存储到全局特征映射中（按样本索引定位）
        self.feature_map['fusion'][indexes] = f_fusion
        self.feature_map['text'][indexes] = f_text
        self.feature_map['audio'][indexes] = f_audio
        self.feature_map['vision'][indexes] = f_vision


    #更新情感特征中心（动态标签基础）
    def update_centers(self):
        def update_single_center(mode): # 嵌套函数：更新单个模态的正/负情感中心
            neg_indexes = self.label_map[mode] < 0 # 负情感样本索引：标签<0（如MOSI的-3~-1）
            if self.args.excludeZero:# 正情感样本索引：排除零值（可选）或包含零值（中性情感）
                pos_indexes = self.label_map[mode] > 0
            else:
                pos_indexes = self.label_map[mode] >= 0
             # 计算正情感中心：正样本特征的平均值
            self.center_map[mode]['pos'] = torch.mean(self.feature_map[mode][pos_indexes], dim=0)
             # 计算负情感中心：负样本特征的平均值
            self.center_map[mode]['neg'] = torch.mean(self.feature_map[mode][neg_indexes], dim=0)

         # 分别更新多模态、文本、音频、视觉的情感中心
        update_single_center(mode='fusion')
        update_single_center(mode='text')
        update_single_center(mode='audio')
        update_single_center(mode='vision')
    
    #初始化标签（单模态 = 多模态标注）
    def init_labels(self, indexes, m_labels):
        # 将多模态原始标注赋值给所有模态的标签（初始状态）
        self.label_map['fusion'][indexes] = m_labels
        self.label_map['text'][indexes] = m_labels
        self.label_map['audio'][indexes] = m_labels
        self.label_map['vision'][indexes] = m_labels
    
    #动态更新单模态标签（核心创新）
    def update_labels(self, f_fusion, f_text, f_audio, f_vision, cur_epoches, indexes, outputs):
        MIN = 1e-8# 避免除以零
        def update_single_label(f_single, mode):# 嵌套函数：更新单个模态的动态标签
           
            # 计算单模态特征到正/负中心的欧氏距离
            d_sp = torch.norm(f_single - self.center_map[mode]['pos'], dim=-1) 
            d_sn = torch.norm(f_single - self.center_map[mode]['neg'], dim=-1) 
             # 计算单模态特征的情感倾向差异（delta_s：负→正增大，正→负减小）
            delta_s = (d_sn - d_sp) / (d_sp + MIN)
            # d_s_pn = torch.norm(self.center_map[mode]['pos'] - self.center_map[mode]['neg'], dim=-1)
            # delta_s = (d_sn - d_sp) / (d_s_pn + MIN)
            # 计算单模态与多模态的情感倾向差异比（alpha：权重因子）
            alpha = delta_s / (delta_f + MIN)
            
             # 计算新标签：融合多模态标签与特征倾向差异（避免标签超出合理范围）
            new_labels = 0.5 * alpha * self.label_map['fusion'][indexes] + \
                        0.5 * (self.label_map['fusion'][indexes] + delta_s - delta_f)
            new_labels = torch.clamp(new_labels, min=-self.args.H, max=self.args.H) # 裁剪到[-H, H]（H为数据集最大标签，如MOSI的3）
            # new_labels = torch.tanh(new_labels) * self.args.H（注释：备用tanh裁剪，平滑标签）

             # 渐进式更新标签：当前epoch权重为2/(n+1)，历史标签权重为(n-1)/(n+1)（避免标签突变）
            n = cur_epoches
            self.label_map[mode][indexes] = (n - 1) / (n + 1) * self.label_map[mode][indexes] + 2 / (n + 1) * new_labels
        
         # 计算多模态融合特征到正/负中心的距离与情感倾向差异
        d_fp = torch.norm(f_fusion - self.center_map['fusion']['pos'], dim=-1) 
        d_fn = torch.norm(f_fusion - self.center_map['fusion']['neg'], dim=-1) 
        # d_f_pn = torch.norm(self.center_map['fusion']['pos'] - self.center_map['fusion']['neg'], dim=-1)
        # delta_f = (d_fn - d_fp) / (d_f_pn + MIN)
        delta_f = (d_fn - d_fp) / (d_fp + MIN)
        
        # 分别更新文本、音频、视觉的动态标签
        update_single_label(f_text, mode='text')
        update_single_label(f_audio, mode='audio')
        update_single_label(f_vision, mode='vision')
