import os
import argparse

from utils.functions import Storage
from config.paths import DATA_ROOT

class ConfigRegression():
    def __init__(self, args):
        # hyper parameters for models
        HYPER_MODEL_MAP = {
            'self_mm': self.__SELF_MM
        }
        # hyper parameters for datasets
        HYPER_DATASET_MAP = self.__datasetCommonParams()

        # normalize
        model_name = str.lower(args.modelName)
        dataset_name = str.lower(args.datasetName)
        # load params
        commonArgs = HYPER_MODEL_MAP[model_name]()['commonParas']
        dataArgs = HYPER_DATASET_MAP[dataset_name]
        dataArgs = dataArgs['aligned'] if (commonArgs['need_data_aligned'] and 'aligned' in dataArgs) else dataArgs['unaligned']#如果 commonArgs['need_data_aligned'] 为 True 且 dataArgs 中有 aligned 键，那么就将 dataArgs['aligned'] 的值赋给 dataArgs。
        # integrate all parameters
        self.args = Storage(dict(vars(args),
                            **dataArgs,#数据集参数
                            **commonArgs,#模型通用常规参数
                            **HYPER_MODEL_MAP[model_name]()['datasetParas'][dataset_name],#针对不同数据集的模型参数
                            ))
    
    def __datasetCommonParams(self):
        root_dataset_dir = DATA_ROOT
        tmp = {
            'mosi':{
                'aligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSI/Processed/aligned_50.pkl'),
                    'seq_lens': (50, 50, 50),
                    # (text, audio, video)
                    'feature_dims': (768, 5, 20),
                    'train_samples': 1284,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Loss' #'Loss'
                },
                'unaligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSI/Processed/unaligned_50.pkl'),
                    'seq_lens': (50, 375, 500),
                    # (text, audio, video)
                    'feature_dims': (768, 5, 20),
                    'train_samples': 1284,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Has0_F1_score' #'Has0_F1_score'\'Loss'\'Has0_acc2_score'
                }
            },
            'mosei':{
                'aligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSEI/Processed/aligned_50.pkl'),
                    'seq_lens': (50, 50, 50),
                    # (text, audio, video)
                    'feature_dims': (768, 74, 35),
                    'train_samples': 16326,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Has0_F1_score'#'Has0_F1_score'\'Loss'
                },
                'unaligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'MOSEI/Processed/unaligned_50.pkl'),
                     # (text, video, audio)
                    'seq_lens': (50, 500, 375),
                    # (text, audio, video)
                    'feature_dims': (768, 74, 35),
                    'train_samples': 16326,
                    'num_classes': 3,
                    'language': 'en',
                    'KeyEval': 'Has0_F1_score' #'Has0_F1_score'\'Loss'
                }
            },
            'sims':{
                'unaligned': {
                    'dataPath': os.path.join(root_dataset_dir, 'SIMS/Processed/unaligned_39.pkl'),
                    # (batch_size, seq_lens, feature_dim)
                    'seq_lens': (39, 400, 55), # (text, audio, video)
                    'feature_dims': (768, 33, 709), # (text, audio, video)
                    'train_samples': 1368,
                    'num_classes': 3,
                    'language': 'cn',
                    'KeyEval': 'Loss', #'F1_score' \'Loss'
                }
            }
        }
        return tmp

    def __SELF_MM(self):
        tmp = {
            'commonParas':{
                'need_data_aligned': False,#False
                'need_model_aligned': False,
                'need_normalized': False,
                'use_bert': True,
                'use_finetune': True,
                'save_labels': False,
                'early_stop': 8,#MOSI:8 MOSEI:8 SIMS:12 Baseline:4
                'update_epochs': 4, # 4,8
                'prompt_dim': 64,
                'prompt_length': 16,
                'distance_boundary': 0.5,#样本级别对比学习的距离边界
                'num_intervals' : 6, #关系抽取对比蒸馏的划分间隔 6 3
                'sample_loss_factor' : 0,#0.5
                'relation_loss_factor': 0, #0.5
                'rkdl' : 0,#1
                'stdl' : 0,#1
                'use_amp': True,
                'freeze_pretrained_encoders': True,
            },
            # dataset
            'datasetParas':{
                'mosi':{
                    # the batch_size of each epoch is update_epochs * batch_size
                    'batch_size': 8,#16,8
                    'learning_rate_bert': 2e-5,# berta:5e-5, roberta:2e-5,4e-4
                    'learning_rate_wave': 1e-5, # wave:1e-5 1e-4
                    'learning_rate_text': 5e-5, # 5e-5
                    'learning_rate_audio': 1e-3,# 1e-3
                    'learning_rate_video': 1e-4,#1e-4 1e-3
                    'learning_rate_other': 1e-3,
                    'weight_decay_bert': 0.01,# berta:0.001 roberta:0.01
                    'weight_decay_wave': 0.001,# 0.001
                    'weight_decay_text': 0.001,# 0.001
                    'weight_decay_audio': 0.01,#0.01
                    'weight_decay_video': 0.001,#0.001 0.01
                    'weight_decay_other': 0.001,
                    # feature subNets
                    't_lstm_hidden_size': 128, #None
                    'a_lstm_hidden_size': 32, #32
                    'v_lstm_hidden_size': 64, #64 32
                    't_lstm_layers': 2, #1
                    'a_lstm_layers': 1, #1
                    'v_lstm_layers': 1, #1
                    'text_out': 768, 
                    'audio_out': 16,
                    'video_out': 32, 
                    't_lstm_dropout': 0.1,#0.0
                    'a_lstm_dropout': 0.0,
                    'v_lstm_dropout': 0.0,
                    't_bert_dropout':0.1,
                    # post feature
                    'post_fusion_dim': 128,#128
                    'post_text_dim':64,
                    'post_audio_dim': 32,#32-->64
                    'post_video_dim': 32,#32-->64
                    'post_fusion_dropout': 0.1,#0.1
                    'post_text_dropout':0.1,#0.1
                    'post_audio_dropout': 0.0,#0.0
                    'post_video_dropout': 0.0,#0.0
                    # res
                    'H': 3.0
                },
                'mosei':{
                    # the batch_size of each epoch is update_epochs * batch_size
                    'batch_size': 64,#32 8 4
                    'learning_rate_bert': 5e-5,
                    'learning_rate_wave': 1e-5, # 1e-4 [5e-5]
                    'learning_rate_text': 5e-5,
                    'learning_rate_audio': 0.005,
                    'learning_rate_video': 1e-4,
                    'learning_rate_other': 1e-3,
                    'weight_decay_bert': 0.001,
                    'weight_decay_wave': 0.001,# 0.001
                    'weight_decay_text': 0.0,
                    'weight_decay_audio': 0.0,
                    'weight_decay_video': 0.0,
                    'weight_decay_other': 0.01,
                    # feature subNets
                    't_lstm_hidden_size': 128,
                    'a_lstm_hidden_size': 64,#32
                    'v_lstm_hidden_size': 64,#32
                    't_lstm_layers': 2,#1
                    'a_lstm_layers': 2,#
                    'v_lstm_layers': 2,#1
                    'text_out': 768, 
                    'audio_out': 16,
                    'video_out': 32, 
                    't_lstm_dropout': 0.0,
                    'a_lstm_dropout': 0.0,
                    'v_lstm_dropout': 0.0,
                    't_bert_dropout':0.1,
                    # post feature
                    'post_fusion_dim': 128,
                    'post_text_dim': 64,#32
                    'post_audio_dim': 32,#16
                    'post_video_dim': 32,#16
                    'post_fusion_dropout': 0.0,#0.0
                    'post_text_dropout': 0.1,#0.1
                    'post_audio_dropout': 0.0,#0.0
                    'post_video_dropout': 0.1,#0.1
                    # res
                    'H': 3.0
                },
                'sims':{
                    # the batch_size of each epoch is update_epochs * batch_size
                    'batch_size': 16,#32
                    'learning_rate_bert': 2e-5,# 5e-5
                    'learning_rate_wave': 1e-5, # 1e-4 [1e-5]
                    'learning_rate_text': 5e-5, #5e-5
                    'learning_rate_audio': 5e-3,#5e-3
                    'learning_rate_video': 5e-3,#5e-3
                    'learning_rate_other': 1e-3,
                    'weight_decay_bert': 0.01,# 0.001
                    'weight_decay_wave': 0.001,# 0.001
                    'weight_decay_text': 0.001,# 0.001
                    'weight_decay_audio': 0.01,# 0.01
                    'weight_decay_video': 0.01,# 0.01
                    'weight_decay_other': 0.001,
                    # feature subNets
                    't_lstm_hidden_size': 128,
                    'a_lstm_hidden_size': 16,#16
                    'v_lstm_hidden_size': 64,#64
                    't_lstm_layers': 2,
                    'a_lstm_layers': 2,
                    'v_lstm_layers': 1,
                    'text_out': 768, 
                    'audio_out': 16,
                    'video_out': 32, 
                    't_lstm_dropout': 0.0,#0.0
                    'a_lstm_dropout': 0.0,#0.0
                    'v_lstm_dropout': 0.0,#0.0
                    't_bert_dropout':0.1,
                    # post feature
                    'post_fusion_dim': 128,
                    'post_text_dim':128,
                    'post_audio_dim': 16,#16
                    'post_video_dim': 32,#32
                    'post_fusion_dropout': 0.0,
                    'post_text_dropout': 0.1,# 0.2
                    'post_audio_dropout': 0.1,# 0.0
                    'post_video_dropout': 0.0,
                    # res
                    'H': 1.0
                },
            },
        }
        return tmp

    def get_config(self):
        return self.args
