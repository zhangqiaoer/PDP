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
from torch.cuda.amp import autocast, GradScaler

from utils.functions import dict_to_str
from utils.metricsTop import MetricsTop

logger = logging.getLogger('MSA')
'''
train: sims  mosi mosei PromptModel
'''
class MMPromptModelAblation():
    def __init__(self, args):
        assert args.train_mode == 'regression'

        self.args = args
        self.args.tasks = "M"#MTAV
        self.metrics = MetricsTop(args.train_mode).getMetics(args.datasetName)

        self.feature_map = {# 1. 特征存储映射
            'fusion': torch.zeros(args.train_samples, args.post_fusion_dim, requires_grad=False).to(args.device),
            'text': torch.zeros(args.train_samples, args.post_text_dim, requires_grad=False).to(args.device),
            'audio': torch.zeros(args.train_samples, args.post_audio_dim, requires_grad=False).to(args.device),
            'vision': torch.zeros(args.train_samples, args.post_video_dim, requires_grad=False).to(args.device),
        }

        self.center_map = {# 2. 特征中心映射 维护各模态“正/负情感”的特征中心
            'fusion': {
                'pos': torch.zeros(args.post_fusion_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_fusion_dim, requires_grad=False).to(args.device),
            },
            'text': {
                'pos': torch.zeros(args.post_text_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_text_dim, requires_grad=False).to(args.device),
            },
            'audio': {
                'pos': torch.zeros(args.post_audio_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_audio_dim, requires_grad=False).to(args.device),
            },
            'vision': {
                'pos': torch.zeros(args.post_video_dim, requires_grad=False).to(args.device),
                'neg': torch.zeros(args.post_video_dim, requires_grad=False).to(args.device),
            }
        }

        self.dim_map = {# 3. 模态维度映射
            'fusion': torch.tensor(args.post_fusion_dim).float(),
            'text': torch.tensor(args.post_text_dim).float(),
            'audio': torch.tensor(args.post_audio_dim).float(),
            'vision': torch.tensor(args.post_video_dim).float(),
        }
        # new labels
        self.label_map = { # 4. 标签映射
            'fusion': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'text': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'audio': torch.zeros(args.train_samples, requires_grad=False).to(args.device),
            'vision': torch.zeros(args.train_samples, requires_grad=False).to(args.device)
        }

        self.name_map = {# 5. 模态名称映射
            'M': 'fusion',
            'T': 'text',
            'A': 'audio',
            'V': 'vision'
        }

    def do_train(self, model, modelBase, dataloader):
        use_amp = getattr(self.args, 'use_amp', True) and self.args.device.type == 'cuda'
        bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']#这是 BERT 模型中不进行权重衰减的参数（通常是偏置和 LayerNorm 的参数）不需要L2正则化
        # 提取各模块参数（按预训练模型/自定义模块分组，适配不同学习率与权重衰减，确保参数高效微调）
        bert_params = list(model.Model.text_model.named_parameters())
        wave_params = list(model.Model.data2vec_model.named_parameters())
        textTrans_params = list(model.Model.trans_l_mem.named_parameters())
        audioTrans_params = list(model.Model.trans_a_mem.named_parameters())
        videoTrans_params = list(model.Model.trans_v_mem.named_parameters())

         # 2. BERT参数分组：需权重衰减（权重）与无需权重衰减（偏置/层归一化）
        bert_params_decay = [p for n, p in bert_params if p.requires_grad and not any(nd in n for nd in bert_no_decay)]
        bert_params_no_decay = [p for n, p in bert_params if p.requires_grad and any(nd in n for nd in bert_no_decay)]
         # 其他模块参数：直接提取（音频预训练模型、自注意力层）
        wave_params = [p for n, p in wave_params if p.requires_grad]
        text_params = [p for n, p in textTrans_params if p.requires_grad]
        audio_params = [p for n, p in audioTrans_params if p.requires_grad]
        video_params = [p for n, p in videoTrans_params if p.requires_grad]

        # model_params_other = [p for n, p in list(model.Model.named_parameters()) if 'text_model' not in n and \
        #                         'audio_model' not in n and 'video_model' not in n]#提取模型中不属于特定子模块的其他参数
        # 3. 自定义模块参数：排除预训练模型与自注意力层，仅保留提示层、模态生成MLP等（“提示微调”核心
        model_params_other = [p for n, p in list(model.Model.named_parameters()) if 'text_model' not in n and \
                                'trans_l_mem' not in n and 'trans_a_mem' not in n and 'trans_v_mem' not in n and \
                                'data2vec_model' not in n and p.requires_grad] 

        optimizer_grouped_parameters = [#包含每个参数组（例如文本模型的参数、音频模型的参数等），并为每个参数组指定不同的学习率和权重衰减系数。
            {'params': bert_params_decay, 'weight_decay': self.args.weight_decay_bert, 'lr': self.args.learning_rate_bert},
            {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': self.args.learning_rate_bert},
            {'params': wave_params, 'weight_decay': self.args.weight_decay_wave, 'lr': self.args.learning_rate_wave},
            {'params': text_params, 'weight_decay': self.args.weight_decay_text, 'lr': self.args.learning_rate_text},
            {'params': audio_params, 'weight_decay': self.args.weight_decay_audio, 'lr': self.args.learning_rate_audio},
            {'params': video_params, 'weight_decay': self.args.weight_decay_video, 'lr': self.args.learning_rate_video},
            {'params': model_params_other, 'weight_decay': self.args.weight_decay_other, 'lr': self.args.learning_rate_other}
        ]
        optimizer_grouped_parameters = [g for g in optimizer_grouped_parameters if len(g['params']) > 0]
        optimizer = optim.Adam(optimizer_grouped_parameters)#配置优化器，其中每一组参数（如 BERT 参数、音频、视频参数等）都有不同的学习率和权重衰减。
        scaler = GradScaler(enabled=use_amp)
        #使用 Adam 优化器，因为它在处理大规模数据和深度网络时表现良好。
        saved_labels = {}
        # init labels
        logger.info("Init labels...")
        with tqdm(dataloader['train']) as td:
            for batch_data in td:
                if self.args.datasetName == 'sims':
                    labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                else : labels_m = batch_data["targets"].view(-1).to(self.args.device)#提取当前批次的目标标签
                indexes = batch_data['index'].view(-1) 
                self.init_labels(indexes, labels_m)#根据数据索引初始化标签数据
        # for name, param in model.named_parameters():
        #    if param.requires_grad:
        #       print("[Trainable]", name)
        #    else:
        #       print("[Frozen]", name)
        # initilize results
        logger.info("Start training...")
        epochs, best_epoch = 0, 0#始化必要的变量（例如损失、预测、真实标签等
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'#根据评估指标决定最小化还是最大化目标（例如，最小化损失或最大化准确度）
        best_valid = 1e8 if min_or_max == 'min' else 0
        # loop util earlystop
        while True: # 循环训练：直到触发早停机制
            epochs += 1
            # train
            y_pred = {'M': [], 'T': [], 'A': [], 'V': []}# 模型预测结果（多模态+单模态）
            y_true = {'M': [], 'T': [], 'A': [], 'V': []}# 真实标签（动态更新后的单模态标签）
            losses = []
            modelBase.eval()#将教师模型设为评估模式（不会计算梯度），用于知识蒸馏。
            model.train()#将当前模型设置为训练模式。
            if getattr(self.args, 'freeze_pretrained_encoders', False):
                model.Model.text_model.eval()
                model.Model.data2vec_model.eval()
            train_loss = 0.0
            left_epochs = self.args.update_epochs # 累积梯度更新步数（可选多批次累积
            ids = []
            with tqdm(dataloader['train']) as td:#遍历训练数据集，处理每个批次的输入和标签。
                for batch_data in td:#遍历训练数据集的每一个批次
                    if left_epochs == self.args.update_epochs:  # 累积梯度：每update_epochs批次更新一次参数（小批量场景模拟大批量训练）
                        optimizer.zero_grad()#清除前一个epochs的梯度。
                    left_epochs -= 1# 递减剩余累积步数

                    text = batch_data["text_tokens"].to(self.args.device)
                    text_mask = batch_data["text_masks"].to(self.args.device)
                    audio = batch_data["audio_inputs"].to(self.args.device)
                    audio_mask = batch_data["audio_masks"].to(self.args.device)
                    vision = batch_data["vision_features"].to(self.args.device)
                    vision_mask = batch_data["vision_masks"].to(self.args.device)
          
                     # 2. 复制教师模型输入（与学生模型输入一致，确保蒸馏目标对齐）
                    text_t = text
                    text_mask_t = text_mask
                    audio_t = audio
                    audio_mask_t = audio_mask
                    vision_t = vision #(16,1,20)
                    vision_mask_t = vision_mask

                    indexes = batch_data['index'].view(-1)
                    if self.args.datasetName == 'sims':
                        labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                    else:
                        labels_m = batch_data["targets"].view(-1).to(self.args.device)

                    missing_mode = batch_data['missing_mode']# 4. 获取当前批次的模态缺失模式
                    # missing_mode = [3 for _ in range(text.size(0))]

                    #forward# 5. 教师模型前向传播（禁用梯度计算，仅生成蒸馏目标
                    with torch.no_grad():  # 禁用梯度计算#modelBase 用于获取教师模型的输出（在知识蒸馏中使用）
                        with autocast(enabled=use_amp):
                            outputBase = modelBase(text_t, text_mask_t, audio_t, audio_mask_t, vision_t, vision_mask_t)
                    # 6. 学生模型前向传播（输入模态缺失模式，生成缺失模态特征
                    with autocast(enabled=use_amp):
                        outputs = model(text, text_mask, audio, audio_mask, vision, vision_mask, missing_mode)#model 执行学生模型的前向传播计算。
                
                    # store results# 7. 存储预测结果与真实标签
                    for m in self.args.tasks:
                        y_pred[m].append(outputs[m].detach().cpu())
                        y_true[m].append(self.label_map[self.name_map[m]][indexes].cpu())
                    
                    ### Classifier module Features # 8. 提取教师-学生特征（用于知识蒸馏损失计算
                    teacher_fusion_h = outputBase['Feature_f']#(B,128)
                    student_fusion_h = outputs['Feature_f']#(B,128)
                
                    # teacher_logits =  outputBase['M']
                    # student_logits =  outputs['M']
                    
                    ### unimodal Features# 提取学生单模态特征（用于模态相似度一致性蒸馏
                    s_ZL = outputs['Feature_t']#(L,B,D)(64,32,128)-->(B,L,D)
                    s_ZA = outputs['Feature_a']#(L,B,D)(64,32,128)
                    s_ZV = outputs['Feature_v']#(L,B,D)(64,32,128)
        
                
                    with autocast(enabled=use_amp):
                        # 9. 知识蒸馏损失1：样本级对比蒸馏损失（SCD，
                        # 核心：拉近同一样本的教师-学生特征距离，推开不同样本的距离
                        loss_contrastive = self.sample_level_contrastive_distillation_loss(teacher_fusion_h, student_fusion_h, self.args.distance_boundary)

                        # 10. 知识蒸馏损失2：模态相似度一致性损失（SaCo，对应NCD
                        # 核心：对齐任意两模态的相似度矩阵，确保模态间分布一致
                        loss_saco = self.saco_loss(s_ZL, s_ZV)+ self.saco_loss(s_ZL, s_ZA) + self.saco_loss(s_ZA, s_ZV)

                        # 11. 基础损失：加权L1损失（多模态等权重，单模态动态权重
                        loss = 0.0
                        for m in self.args.tasks:#针对每个任务（如分类任务、回归任务等）计算损失。预测结果与真实标签之间的损失
                            loss += self.weighted_loss(outputs[m], self.label_map[self.name_map[m]][indexes], \
                                                        indexes=indexes, mode=self.name_map[m])

                        # 12. 总损失：基础损失 + 蒸馏损失（权重平衡，实验验证3和5为最优权重
                        ablation_type = getattr(self.args, "ablation_type", "")
                        if ablation_type == "no_scd":
                            loss = loss + 3*loss_saco
                        elif ablation_type == "no_ncd":
                            loss = loss + 5*loss_contrastive
                        else:
                            loss = loss + 3*loss_saco + 5*loss_contrastive#权重 3 和 5 是为了平衡不同损失项的影响
                    #loss = loss +  5*loss_contrastive
                    #loss = loss + 3*loss_saco
                    
                    # 13. 反向传播：计算梯度（仅更新学生模型参数）
                    scaler.scale(loss).backward()
                    train_loss += loss.item()#将当前批次的损失加入到 train_loss 中，后续会计算整个训练集的平均损失。

                     # 14. 更新特征存储与动态标签NCD策略的核心步骤）
                    ##update features获取当前批次的特征（文本、音频、视觉、融合特征），并使用 detach() 方法将其从计算图中分离出来，避免在更新特征时对这些特征进行反向传播。
                      # 提取中间特征（detach：不参与梯度计算，避免影响训练）
                    f_fusion = outputs['Feature_f'].detach().float()
                    f_text = outputs['Feature_t'].detach().float()
                    f_audio = outputs['Feature_a'].detach().float()
                    f_vision = outputs['Feature_v'].detach().float()
                    if epochs > 1: # 第1个epoch后开始更新标签（确保初始特征中心稳定）
                        self.update_labels(f_fusion, f_text, f_audio, f_vision, epochs, indexes, outputs)

                    self.update_features(f_fusion, f_text, f_audio, f_vision, indexes)# 更新特征存储（用于后续中心计算
                    self.update_centers()# 更新特征中心（用于下一轮标签更新与蒸馏损失计算）
                    
                    # update parameters
                    if not left_epochs:#参数更新：累积到指定批次后更新
                        # update
                        scaler.step(optimizer)#根据反向传播计算出的梯度更新学生模型参数
                        scaler.update()
                        left_epochs = self.args.update_epochs# 重置累积步数
                if not left_epochs:#确保最后一批次的梯度也被更新（即 left_epochs == 0）
                    # update
                    scaler.step(optimizer)
                    scaler.update()
            train_loss = train_loss / len(dataloader['train'])#计算每个训练周期的平均损失，len(dataloader['train']) 表示训练集的批次数量
            logger.info("TRAIN-(%s) (%d/%d/%d)>> loss: %.4f " % (self.args.promptModelName, \
                        epochs-best_epoch, epochs, self.args.cur_time, train_loss))#打印当前训练的损失和相关信息（如模型名称、训练周期、当前时间等）
            for m in self.args.tasks:
                pred, true = torch.cat(y_pred[m]), torch.cat(y_true[m])
                train_results = self.metrics(pred, true)
                logger.info('%s: >> ' %(m) + dict_to_str(train_results))#对每个任务计算指标（如准确率、F1 分数等），并记录下来。
           
            # validation # 1. 验证阶段：评估学生模型在验证集上的泛化能力
            val_results = self.do_test(model, dataloader['valid'], mode="VAL")#VAL  
            cur_valid = val_results[self.args.KeyEval]#Loss Has0_F1_score
          
           # 2. 测试阶段：每轮验证后测试（可选，最终结果取最佳epoch的测试值）
            test_results = self.do_test(model, dataloader['test'], mode="TEST")
            
            # # 2. 测试阶段：每轮验证后测试（可选，最终结果取最佳epoch的测试值）
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)#如果当前的验证结果比历史最佳结果更好（根据 min_or_max 确定是最小化还是最大化），则保存当前模型。
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                # save model # 保存学生模型参数
                torch.save(model.cpu().state_dict(), self.args.model_save_path)#将模型的状态字典保存到文件。
                model.to(self.args.device)
            
            # save labels # 4. 保存标签（可选，用于分析标签动态变化
            if self.args.save_labels:#如果设置了 save_labels，则保存当前训练周期的标签
                tmp_save = {k: v.cpu().numpy() for k, v in self.label_map.items()}
                tmp_save['ids'] = ids
                saved_labels[epochs] = tmp_save
           
            # 早停机制：若连续early_stop个epoch无提升，停止训练
            if epochs - best_epoch >= self.args.early_stop:#如果训练的周期数超过了 early_stop 设置的阈值，则触发早停机制。此时保存标签并返回，终止训练。
                if self.args.save_labels: # 保存所有epoch的标签（用于后续可视化分析，如t-SNE展示标签分布）
                    with open(os.path.join(self.args.res_save_dir, f'{self.args.promptModelName}-{self.args.datasetName}-labels.pkl'), 'wb') as df:
                        plk.dump(saved_labels, df, protocol=4)
                return # 退出训练循环

    #验证 / 测试集评估（无梯度计算）
    def do_test(self, model, dataloader, mode="VAL"):
        use_amp = getattr(self.args, 'use_amp', True) and self.args.device.type == 'cuda'
        model.eval()#将模型切换为评估模式（关闭 dropout、批量归一化等训练特有操作）
        y_pred = {'M': [], 'T': [], 'A': [], 'V': []}#字典，存储各模态（多模态 M、文本 T、音频 A、视觉 V）的预测结果和真实标签（列表形式，后续拼接为张量）。
        y_true = {'M': [], 'T': [], 'A': [], 'V': []}
        test_logits = []## 备用：存储测试集特征与预测输出（用于后续可视化，如t-SNE
        test_features_t = []
        test_features_a = []
        test_features_v = []
        test_features_f = []
        eval_loss = 0.0#累计评估过程中的损失值
        # criterion = nn.L1Loss()
       
        with torch.no_grad():#关闭梯度计算，节省内存并加速评估。
            with tqdm(dataloader) as td:#使用tqdm库显示评估进度条
                for batch_data in td:#遍历数据加载器中的批量数据
                    text = batch_data["text_tokens"].to(self.args.device)#文本特征及其掩码（标记有效序列位置），迁移到模型所在设备（GPU/CPU）
                    text_mask = batch_data["text_masks"].to(self.args.device)

                    audio = batch_data["audio_inputs"].to(self.args.device)
                    audio_mask = batch_data["audio_masks"].to(self.args.device)

                    vision = batch_data["vision_features"].to(self.args.device)
                    vision_mask = batch_data["vision_masks"].to(self.args.device)

                    missing_mode = batch_data['missing_mode']#记录当前批次样本的模态缺失模式（如缺失文本 / 音频 / 视觉）
                    
                    # smissing_mode = [0 for _ in range(text.size(0))]

                    if self.args.datasetName == 'sims':
                        labels_m = batch_data['targets']['M'].to(self.args.device).view(-1)
                    else:
                        labels_m = batch_data["targets"].view(-1).to(self.args.device)

                    with autocast(enabled=use_amp):
                        outputs = model(text, text_mask, audio, audio_mask, vision, vision_mask, missing_mode)#前向传播，输入各模态特征、掩码和缺失模式，返回包含预测结果和特征的字典。
                    # if mode == "TEST" :# 备用：存储测试集特征与预测输出
                    #     test_features_t.append(outputs['Feature_t'].cpu())
                    #     test_features_a.append(outputs['Feature_a'].cpu())
                    #     test_features_v.append(outputs['Feature_v'].cpu())
                    #     test_features_f.append(outputs['Feature_f'].cpu())
                    #     test_logits.append(outputs['M'].cpu())
                        
                        loss = self.weighted_loss(outputs['M'], labels_m)#计算多模态预测结果（outputs['M']）与真实标签（labels_m）的加权损失（如加权 MSE/L1 损失）。
                    eval_loss += loss.item()#累计当前批次的损失值
                    y_pred['M'].append(outputs['M'].cpu())#将当前批次的多模态预测结果（outputs['M']）和真实标签（labels_m）转移到 CPU，并添加到y_pred['M']和y_true['M']列表中
                    y_true['M'].append(labels_m.cpu())
        eval_loss = eval_loss / len(dataloader) # 计算评估阶段平均损失
        logger.info(mode+"-(%s)" % self.args.promptModelName + " >> loss: %.4f " % eval_loss)#通过日志记录当前评估模式（VAL/TEST）、模型名称（promptModelName）和平均损失值（保留 4 位小数）
        pred, true = torch.cat(y_pred['M']), torch.cat(y_true['M'])#将所有批次的预测结果和真实标签拼接为完整张量（形状为[总样本数]）。
        eval_results = self.metrics(pred, true)#计算评估指标
        logger.info('M: >> ' + dict_to_str(eval_results))
        eval_results['Loss'] = eval_loss#将平均损失添加到指标字典中
        # if mode == "TEST":# 备用：保存测试集特征与预测
        #     feature_tensor_t = torch.cat(test_features_t, dim=0)  # shape: [N, D]
        #     feature_tensor_f = torch.cat(test_features_f, dim=0)  # shape: [N, D]
        #     feature_tensor_a = torch.cat(test_features_a, dim=0)  # shape: [N, D]
        #     feature_tensor_v = torch.cat(test_features_v, dim=0)  # shape: [N, D]
        #     logits_tensor = torch.cat(test_logits, dim=0)     # shape: [N]
        #     labels_tensor = torch.cat(y_true['M'], dim=0)  

        #     os.makedirs(save_dir, exist_ok=True)
        #     torch.save(feature_tensor_t, os.path.join(save_dir, "test_featurest_6.pt"))
        #     torch.save(feature_tensor_a, os.path.join(save_dir, "test_featuresa_6.pt"))
        #     torch.save(feature_tensor_v, os.path.join(save_dir, "test_featuresv_6.pt"))
        #     torch.save(feature_tensor_f, os.path.join(save_dir, "test_featuresf_6.pt"))
        #     torch.save(logits_tensor, os.path.join(save_dir, "test_logits_6.pt"))
        #     torch.save(labels_tensor, os.path.join(save_dir, "test_labels_6.pt"))
        return eval_results
    
    #加权 L1 损失（基础损失函数）
    def weighted_loss(self, y_pred, y_true, indexes=None, mode='fusion'):
        y_pred = y_pred.view(-1)# 展平预测与真实标签（适配批量计算）
        y_true = y_true.view(-1)#将 y_pred 和 y_true 展平为 1 维张量（形状 [N]）
        if mode == 'fusion':#融合模式
            weighted = torch.ones_like(y_pred)#生成与 y_pred 形状相同、元素全为 1 的权重张量。
        else:
            weighted = torch.tanh(torch.abs(self.label_map[mode][indexes] - self.label_map['fusion'][indexes]))
            #计算单模态标签与融合模态标签的绝对差异（衡量单模态与融合模态的预测偏差）对差异值应用双曲正切函数（将差异压缩到 [0,1] 区间，避免权重过大）。
         # 加权L1损失（对异常值鲁棒，情感回归任务常用
        loss = torch.mean(weighted * torch.abs(y_pred - y_true))#通过权重调整，让模型更关注单模态与融合模态偏差大的样本，提升单模态预测的准确
        return loss#例如：若文本模态对某样本的标签与融合模态标签差异大（说明文本模态预测不准），则该样本的权重会增大，模型训练时会优先修正该样本的文本模态预测偏差。

    #更新特征存储（特征中心计算基础）
    def update_features(self, f_fusion, f_text, f_audio, f_vision, indexes):
        self.feature_map['fusion'][indexes] = f_fusion
        self.feature_map['text'][indexes] = f_text#更新最新模态特征 
        self.feature_map['audio'][indexes] = f_audio
        self.feature_map['vision'][indexes] = f_vision

    def update_features_1(self, f_fusion, f_text, f_audio, f_vision, indexes):
        self.feature_map['fusion'][indexes] = f_fusion
        self.feature_map['text'][indexes] = f_text
        self.feature_map['audio'][indexes] = f_audio
        self.feature_map['vision'][indexes] = f_vision

    #计算情感特征中心（NCD 策略基础）
    def update_centers(self):
        def update_single_center(mode):
            neg_indexes = self.label_map[mode] < 0# 负情感样本索引：标签<0（如MOSI的-3~-1）
            if self.args.excludeZero:# 正情感样本索引：排除零值（可选）或包含零值（中性情感）
                pos_indexes = self.label_map[mode] > 0
            else:
                pos_indexes = self.label_map[mode] >= 0#正样本为标签 ≥ 0 的样本（包含中性标签 0）。
            # 计算正情感中心：正样本特征的平均值（聚类中心
            self.center_map[mode]['pos'] = torch.mean(self.feature_map[mode][pos_indexes], dim=0)
            self.center_map[mode]['neg'] = torch.mean(self.feature_map[mode][neg_indexes], dim=0) # 计算负情感中心：负样本特征的平均值

        update_single_center(mode='fusion')#所有模态正负特征中心的更新
        update_single_center(mode='text')
        update_single_center(mode='audio')
        update_single_center(mode='vision')
    
    #初始化标签
    def init_labels(self, indexes, m_labels):
        # 将多模态原始标注赋值给所有模态的标签（初始状态
        self.label_map['fusion'][indexes] = m_labels
        self.label_map['text'][indexes] = m_labels
        self.label_map['audio'][indexes] = m_labels
        self.label_map['vision'][indexes] = m_labels
    
    #动态更新单模态标签
    def update_labels(self, f_fusion, f_text, f_audio, f_vision, cur_epoches, indexes, outputs):
        MIN = 1e-8# 避免除以零
        def update_single_label(f_single, mode):# # 嵌套函数：更新单个模态的动态标签
            # 计算单模态特征到正/负中心的欧氏距离（衡量特征的情感倾向）
            d_sp = torch.norm(f_single - self.center_map[mode]['pos'], dim=-1) #单模态特征 f_single 与该模态正中心的 L2 距离
            d_sn = torch.norm(f_single - self.center_map[mode]['neg'], dim=-1) #单模态特征与该模态负中心的 L2 距离
            # 计算单模态特征的情感倾向偏移（delta_s：负→正增大，正→负减小）
            delta_s = (d_sn - d_sp) / (d_sp + MIN)#衡量单模态特征相对正负中心的分布偏移，计算方式为 “（到负中心距离 - 到正中心距离）除以到正中心距离”。
            # d_s_pn = torch.norm(self.center_map[mode]['pos'] - self.center_map[mode]['neg'], dim=-1)
            # delta_s = (d_sn - d_sp) / (d_s_pn + MIN)
            alpha = delta_s / (delta_f + MIN) # 计算单模态偏移相对于融合模态偏移的比例（alpha：权重因子）
             
             # 计算新标签：融合多模态标签与特征倾向偏移（避免标签超出合理范围）
            new_labels = 0.5 * alpha * self.label_map['fusion'][indexes] + \
                        0.5 * (self.label_map['fusion'][indexes] + delta_s - delta_f)#计算新标签 new_labels
             # 裁剪标签到[-H, H]（H为数据集最大标签，如MOSI的3，避免极端值）
            new_labels = torch.clamp(new_labels, min=-self.args.H, max=self.args.H)#将新标签裁剪到 [-H, H] 区间
            # new_labels = torch.tanh(new_labels) * self.args.H

            # 渐进式更新标签：当前epoch权重为2/(n+1)，历史标签权重为(n-1)/(n+1)（避免标签突变）
            n = cur_epoches
            self.label_map[mode][indexes] = (n - 1) / (n + 1) * self.label_map[mode][indexes] + 2 / (n + 1) * new_labels
            #采用 “滑动平均” 更新策略：当前标签 = 历史标签 ×(n-1)/(n+1) + 新标签 ×2/(n+1) 平滑更新单模态标签

         # 计算融合模态特征到正/负中心的距离与情感倾向偏移（作为单模态更新的基准）
        d_fp = torch.norm(f_fusion - self.center_map['fusion']['pos'], dim=-1) 
        d_fn = torch.norm(f_fusion - self.center_map['fusion']['neg'], dim=-1) #计算融合特征 f_fusion 到融合模态正负中心的距离 d_fp/d_fn
        # d_f_pn = torch.norm(self.center_map['fusion']['pos'] - self.center_map['fusion']['neg'], dim=-1)
        # delta_f = (d_fn - d_fp) / (d_f_pn + MIN)
        delta_f = (d_fn - d_fp) / (d_fp + MIN)#融合模态的分布偏移（含义同 delta_s，作为单模态更新的基准
        
        update_single_label(f_text, mode='text')#更新所有单模态标签
        update_single_label(f_audio, mode='audio')
        update_single_label(f_vision, mode='vision')
    

    #样本级对比蒸馏（SCD
    # 该损失函数通过两个核心约束让学生模型学习教师模型的特征分布：
    # 拉近正样本对：最小化同一样本在学生和教师模型中特征的距离（让学生模仿教师对同一样本的特征编码）。
    # 推开负样本对：当学生特征与其他样本的教师特征距离小于 eta 时，施加惩罚（确保学生特征与非同类样本的教师特征保持足够距离）。
    def sample_level_contrastive_distillation_loss(self, teacher_representations, student_representations, eta=0.5):#eta：预定义的距离边界（margin），用于控制负样本对的损失计算（默认值 0.5）
        assert student_representations.shape == teacher_representations.shape, \
            "Student and teacher representations must have the same shape."
        N = student_representations.size(0)#获取样本数量 N（特征张量的第 0 维）
        loss = 0.0
        
        for i in range(N):#遍历每个样本 i（从 0 到 N-1），分别计算该样本的 “正样本对损失” 和 “负样本对损失”。
           # 正样本对：同一样本的学生-教师特征距离（最小化
           pos_distance = torch.norm(student_representations[i] - teacher_representations[i], p=2) ** 2#计算 L2 范数（欧氏距离），衡量两个特征的差异。对距离进行平方，增强差异的惩罚力度
           loss += pos_distance#将当前样本的正样本对损失累加到总损失中
           # 负样本对：学生样本i与教师样本j（j≠i）的距离（推开
           for j in range(N):
               if i != j:#当前样本 i 的学生特征与其他样本 j（j ≠ i）的教师特征（即 student[i] 与 teacher[j]）。
                neg_distance = torch.norm(student_representations[i] - teacher_representations[j], p=2)#计算学生特征 i 与教师特征 j 的欧氏距离
                # 裁剪损失：仅当距离<eta时施加惩罚（确保负样本对距离足够远）
                margin_loss = torch.clamp(eta - neg_distance, min=0) ** 2#裁剪函数，当 neg_distance < eta 时，输出 eta - neg_distance（表示负样本对距离过近，需要惩罚）；否则输出 0（距离足够远，无需惩罚）。
                loss += margin_loss#将当前负样本对的损失累加到总损失中。
        # Normalize by the total number of pairs
        total_pairs = N * (N - 1)
        loss = loss / total_pairs#将总损失除以总样本对数量，进行归一化
        return loss
    
    #L2归一化（确保特征模长为1，使内积等价于余弦相似度
    def l2_normalize(self, vectors: torch.Tensor) -> torch.Tensor:
        """
        L2-normalize a batch of vectors.
        :param vectors: Tensor of shape (N, D)
        :return: L2-normalized tensor of shape (N, D)
        """
        return F.normalize(vectors, p=2, dim=1, eps=1e-8)

    #计算相似度矩阵（内积，归一化后为余弦相似度
    def compute_similarity_matrix(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute inner product similarity matrix for a batch of embeddings.
        :param embeddings: Tensor of shape (N, D)
        :return: similarity matrix of shape (N, N)
        """
        #若输入嵌入已通过 l2_normalize 归一化（模长为 1），则内积等价于余弦相似度（此时内积 = 向量夹角的余弦值）
        return torch.matmul(embeddings, embeddings.T)
   
    #模态相似度一致性损失（NCD，  SaCo 损失（Similarity Consistency Loss，相似度一致性损失）
    #对齐不同模态的相似度矩阵，确保模态间邻域分布一致
    def saco_loss(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute SaCo loss between image and text embeddings using PyTorch.
        :param image_embeddings: shape (N, D)
        :param text_embeddings: shape (N, D)
        :return: scalar loss tensor
        """
        # L2-normalize
        image_embeddings = self.l2_normalize(image_embeddings)#对图像和文本特征进行 L2 归一化（模长为 1）
        text_embeddings = self.l2_normalize(text_embeddings)#L2归一化（特征模长为1，相似度=余弦相似度）

        # Compute similarity matrices# 2. 计算两模态的相似度矩阵（N×N，N为样本数）
        S_I = self.compute_similarity_matrix(image_embeddings)  # (N, N)计算余弦相似度矩阵
        S_T = self.compute_similarity_matrix(text_embeddings)  # (N, N)
        # torch.abs(S_I - S_T)：计算两个相似度矩阵对应元素的绝对差（L1 距离），得到形状为 (N, N) 的差异矩阵。
        # torch.mean(...)：对差异矩阵取平均值，得到标量损失值。
         # 3. 计算相似度矩阵的L1距离（平均绝对误差
        loss = torch.mean(torch.abs(S_I - S_T))
        return loss
        
    ### 4-- Soft Target Distillation Loss, STDL
    def soft_target_distillation_loss(self, student_logits, teacher_logits, labels, temperature=4.0, alpha=0.5):
        """
        计算软目标蒸馏损失 (Soft Target Distillation Loss)
        :param student_logits: 学生模型的输出 logits (batch_size, num_classes)
        :param teacher_logits: 教师模型的输出 logits (batch_size, num_classes)
        :param labels: 真实标签 (batch_size,)
        :param temperature: 蒸馏温度参数
        :param alpha: 软目标损失的权重
        :return: 软目标蒸馏损失
        """
        # 计算 Soft Target 的 KL 散度损失
        soft_teacher = F.log_softmax(teacher_logits / temperature, dim=1)#对教师 logits 应用 log-softmax，得到教师的软标签分
        soft_student = F.softmax(student_logits / temperature, dim=1)
        kl_loss = F.kl_div(soft_teacher, soft_student, reduction="batchmean") * (temperature ** 2)
        #计算两个分布的 KL 散度（衡量分布差异），reduction="batchmean" 表示对批次取平均。补偿温度对梯度的影响

        labels = labels.view(-1, 1)  # 变成 (batch_size, 1)
        #真实标签从 1 维张量 [batch_size,] 重塑为 2 维张量 [batch_size, 1]，确保与学生模型输出（[batch_size, 1]）的形状匹配，便于后续计算损失。
        # 计算监督学习的mse损失
        regression_loss = F.mse_loss(student_logits, labels)#计算学生模型输出与真实标签的均方误差（MSE），属于硬标签监督损失

        # 结合两种损失最终损失为软目标损失（kl_loss）和硬目标损失（regression_loss）的加权和
        return alpha * kl_loss + (1 - alpha) * regression_loss
    
