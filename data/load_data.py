import os
import logging
import pickle
import numpy as np
import random
import pandas as pd
import torchaudio

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
from config.paths import dataset_dir, pretrained_dir

__all__ = ['MMDataLoader']

logger = logging.getLogger('MSA')

class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode#默认为train,加载训练集
        self.args = args
        DATA_MAP = {
            'mosi': self.__init_mosi,
            'mosei': self.__init_mosei,
            'sims': self.__init_sims,
        }
        DATA_MAP[args.datasetName]()

    def __init_mosi(self):
        # with open(self.args.dataPath, 'rb') as f:#通过 pickle 文件，它可以将整个数据集（包括多模态特征和标签）保存成一个文件，在需要时直接加载
        #     data = pickle.load(f)
        # if self.args.use_bert:
        #     self.text = data[self.mode]['text_bert'].astype(np.float32) # BERT文本特征（若启用）
        # else:
        #     self.text = data[self.mode]['text'].astype(np.float32) # 原始文本特征
        # self.vision = data[self.mode]['vision'].astype(np.float32)# 视觉特征
        # self.audio = data[self.mode]['audio'].astype(np.float32)
        # self.rawText = data[self.mode]['raw_text']# 原始文本（未编码）
        # self.ids = data[self.mode]['id'] # 样本ID（视频ID+片段ID）
        # # 标签存储（M表示多模态融合标签，T/A/V分别对应文本/音频/视频单模态标签）
        # self.labels = {
        #     'M': data[self.mode][self.args.train_mode+'_labels'].astype(np.float32)
        # }
        # if self.args.datasetName == 'sims':
        #     for m in "TAV":
        #         self.labels[m] = data[self.mode][self.args.train_mode+'_labels_'+m]

        # logger.info(f"{self.mode} samples: {self.labels['M'].shape}") # # 打印当前模式（train/val/test）的样本数量（标签维度反映样本数）

        # if not self.args.need_data_aligned:# # 若无需数据对齐（如MulT处理非对齐数据），加载各模态时序长度
        #     self.audio_lengths = data[self.mode]['audio_lengths']
        #     self.vision_lengths = data[self.mode]['vision_lengths']
        # self.audio[self.audio == -np.inf] = 0

        # if  self.args.need_normalized: # # 若需特征标准化（默认启用，确保各模态特征尺度一致）
        #     self.__normalize()


        # Raw MOSEI files live under $PDP_DATA_ROOT/MOSEI (see config/paths.py)
        data_root = dataset_dir('MOSEI')
        csv_path = os.path.join(data_root, 'label.csv')
        audio_directory = os.path.join(data_root, 'wav')
        vision_file_path = os.path.join(data_root, 'Processed', 'unaligned_50.pkl')

        #数据加载与预处理 的部分，它侧重于从外部数据源（如 CSV 文件、WAV 文件、PKL 文件）读取数据，并对其进行必要的预处理。
        df = pd.read_csv(csv_path)
        df = df[df['mode']==self.mode].sort_values(by=['video_id','clip_id']).reset_index()# 筛选当前模式（self.mode：train/val/test）的样本，并按“video_id→clip_id”排序，重置索引
       
        #1- store labels多模态情感得分标签
        self.targets_M = df['label']# 1- 存储多模态融合标签（CMU-MOSI的情感得分范围为-3~+3，对应“强烈负面→强烈正面”）
        
        #2- store texts
        df['text'] = df['text'].str[0]+df['text'].str[1::].apply(lambda x: x.lower())# 2- 文本预处理：首字母保留原大小写，后续字母转为小写（统一文本格式，减少噪声）
        self.texts = df['text']# 存储预处理后的原始文本
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_dir('roberta-large')) #加载 RoBERTa 的分词器，准备将后续的文本数据进行编码。
        
        #3- store audio# 3- 音频文件路径收集：为每个样本关联对应的WAV音频文件
        self.audio_file_paths = []
        ## loop through the csv entries
        for i in range(0,len(df)):
            file_name = str(df['video_id'][i])+'/'+str(df['clip_id'][i])+'.wav'  # 音频文件名格式：{video_id}/{clip_id}.wav（如“video1/clip0.wav”）
            file_path = audio_directory + "/" + file_name # 拼接完整音频路径（音频文件夹路径+文件名）
            self.audio_file_paths.append(file_path)# 存储所有样本的音频路径
        # 加载 Wav2Vec2 的特征提取器，用于将原始 WAV 音频转换为音频特征。
        self.feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1,  # 特征维度：1D（音频为时序信号）
                                                          sampling_rate=16000,  # 采样率：16kHz（Wav2Vec2默认采样率，适配多数音频数据）
                                                          padding_value=0.0,  # 填充值：音频长度不足时用0填充
                                                          do_normalize=True,  # 特征标准化：将音频特征归一化到均值0、方差1（常用操作，平衡各模态尺度）
                                                          return_attention_mask=True)# 返回注意力掩码：标记音频有效部分（排除填充区域）

        # 5- store vision from pkl
        data = pickle.load(open(vision_file_path, 'rb'))# 5- 从PKL文件加载视觉特征（预处理后的原始视觉特征，如面部特征序列）
        data = data[self.mode]
        vision_key = 'visionRaw' if 'visionRaw' in data else 'vision'
        self.vision_features = []# 初始化视觉特征、样本ID存储列表
        # self.video_lengths=[]
        self.ids = []
        # 构建“视觉样本ID→索引”的字典（视觉数据中ID格式为“video_id$_$clip_id”，用于快速匹配）
        id_to_index = {vid_id: idx for idx, vid_id in enumerate(data['id'])}#将视觉样本ID映射到其在 pkl 文件中的索引位置。
        ## loop through the csv entries
        for i in range(0, len(df)):# 遍历CSV中每个样本(每一行)，匹配并加载对应的视觉特征
            video_clip_id = str(df['video_id'][i]) + '$_$' + str(df['clip_id'][i]) # 过 video_id 和 clip_id 生成一个唯一的 video_clip_id
            index = id_to_index.get(video_clip_id, None)# 并使用字典 id_to_index 查找对应的视觉特征
            if index is None:
                raise ValueError(f"Missing vision feature for id: {video_clip_id}")
            video_fea = data[vision_key][index] # 提取该样本的视觉原始特征（如面部关键点序列、表情特征矩阵） 提取视觉特征
            self.vision_features.append(video_fea)# 存储视觉特征
            # video_len=data['vision_lengths'][index]
            # self.video_lengths.append(video_len)
            self.ids.append(data['id'][index])# 存储视觉样本ID（用于后续校验）
        self.__gen_mask1__()

    
    def __init_mosei(self):
        return self.__init_mosi()

    def __init_sims(self):
        return self.__init_mosi()

#模态特征截断（统一时序长度）
    def __truncated(self):
         # 注释：手动将数据集输入特征截断到指定长度（适配模型固定输入要求）
        # NOTE: Here for dataset we manually cut the input into specific length.
        def Truncated(modal_features, length): # 嵌套函数：实现单模态特征的截断逻辑，参数为“模态特征”和“目标截断长度”
            if length == modal_features.shape[1]:#若目标长度与特征当前长度一致，直接返回（无需截断）
                return modal_features
            truncated_feature = []
            padding = np.array([0 for i in range(modal_features.shape[2])])# 生成填充向量（维度与模态特征的特征维度一致，值全为0，用于判断填充位置）
            for instance in modal_features:# 逐样本处理，定位有效特征起始位置并截断
                for index in range(modal_features.shape[1]): # 遍历单样本的每个时序位置（如视觉帧、文本词）
                    if((instance[index] == padding).all()):# 若为填充：检查从当前位置截断后是否超出总长度，是则取当前位置开始的20个单位（可能含填充）
                        if(index + length >= modal_features.shape[1]):
                            truncated_feature.append(instance[index:index+20])
                            break
                    else:                        
                        truncated_feature.append(instance[index:index+20]) # 若为有效特征：从当前位置开始截断指定长度（length），直接添加并跳出循环
                        break
            truncated_feature = np.array(truncated_feature)#将截断后的特征列表转为NumPy数组，保持格式统一
            return truncated_feature
                       
        text_length, audio_length, video_length = self.args.seq_lens## 从超参数中获取文本、音频、视觉的目标时序长度
        self.vision = Truncated(self.vision, video_length)# 分别对视觉、文本、音频特征执行截断，覆盖原特征变量
        self.text = Truncated(self.text, text_length)
        self.audio = Truncated(self.audio, audio_length)

#视觉特征标准化（消除尺度与异常值）
    def __normalize(self):
        # (num_examples,max_len,feature_dim) -> (max_len, num_examples, feature_dim)
         # 注释：特征形状转换：(样本数, 最大时序长度, 特征维度) → (最大时序长度, 样本数, 特征维度)
        self.vision_features = np.transpose(self.vision_features, (1, 0, 2))
        # for visual and audio modality, we average across time
        # here the original data has shape (max_len, num_examples, feature_dim)
        # after averaging they become (1, num_examples, feature_dim)
        ## 注释：对视觉模态沿时序维度求平均（音频模态同理，可能单独处理音频）
        self.vision_features = np.mean(self.vision_features, axis=0, keepdims=True)

        # remove possible NaN values# 注释：移除可能存在的NaN值（替换为0，避免模型训练中数值错误）
        self.vision_features[self.vision_features != self.vision_features] = 0
        # 特征形状转回：(1, 样本数, 特征维度) → (样本数, 1, 特征维度)，与原始格式一致
        self.vision_features = np.transpose(self.vision_features, (1, 0, 2))

    # def __len__(self):
    #     return len(self.labels['M'])

    # def get_seq_len(self):
    #     if self.args.use_bert:
    #         return (self.text.shape[2], self.audio.shape[1], self.vision.shape[1])
    #     else:
    #         return (self.text.shape[1], self.audio.shape[1], self.vision.shape[1])

    # def get_feature_dim(self):
    #     return self.text.shape[2], self.audio.shape[2], self.vision.shape[2]

 #返回情感标签列表self.targets_M的长度，确定当前数据集（如 CMU-MOSI 的训练集 / 验证集 / 测试集）的样本总数  
    def __len__(self):
        return len(self.targets_M)

  #：返回三模态时序长度（适配模型输入）  
    def get_seq_len(self):
       ###mosi
        return (96,299,500)
        ###'mosei':
        #return (96,299,500)


    def get_feature_dim(self):
        # ### mosi
        # return 1024,768,20
        ##moseo
        return 1024,768,35

#生成视觉模态掩码（标记有效帧） 
    def __gen_mask1__(self):
        ## 步骤1：计算视觉特征沿最后一维（特征维度）的和，识别填充帧（全零帧）
        vision_tmp = torch.sum(torch.tensor(self.vision_features), dim=-1)
        ## 步骤2：生成掩码（True=有效帧，False=填充帧）：非零帧为有效，零帧为填充
        vision_mask = ~(vision_tmp == 0)
        # # 步骤3：强制将每个样本的第1帧设为有效（避免全掩码导致模型无法学习）
        for i in range(len(self.vision_features)):
            vision_mask[i][0] = True
        # # 步骤4：掩码类型转为整数（1=有效，0=填充），适配模型输入格式
        self.vision_masks = vision_mask.to(torch.int)

 #生成模态缺失模式   
    def get_missing_mode(self):
        if self.args.full_data:# 场景1：若启用“全数据模式”（无模态缺失），返回模式6（对应“文本+音频+视觉全可用”）
            return 6
        fixed_missing_mode = getattr(self.args, 'missing_mode', -1)
        if fixed_missing_mode >= 0:
            if fixed_missing_mode > 6:
                raise ValueError(f"missing_mode must be in [-1, 6], got {fixed_missing_mode}")
            return fixed_missing_mode
        if random.random() < self.args.incomplete_data_rate:# 场景2：按“缺失数据率”随机生成模态缺失模式#random.random()，它返回一个 [0, 1) 区间内的随机浮动数果这个随机数小于 self.args.incomplete_data_rate，则表示触发了缺失数据的情况
            return random.randint(0, 5)# 生成0-5的随机整数（对应6种模态缺失场景，标准配置）
        else: # 场景3：未触发缺失，返回模式6（全模态可用）
            return 6   

    # def __getitem__(self, index):
    #     sample = {
    #         'raw_text': self.rawText[index],
    #         'text': torch.Tensor(self.text[index]), 
    #         'audio': torch.Tensor(self.audio[index]),
    #         'vision': torch.Tensor(self.vision[index]),
    #         'index': index,
    #         'id': self.ids[index],
    #         'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()},
    #         'missing_mode': self.get_missing_mode(),
    #         # 'missing_mode': self.get_missing_modes_triple(),
    #         # 'missing_mode_test': self.get_missing_modes_triple_test()
    #     } 
    #     if not self.args.need_data_aligned:
    #         sample['audio_lengths'] = self.audio_lengths[index]
    #         sample['vision_lengths'] = self.vision_lengths[index]
    #     return sample
    
 #每当需要加载一个批次（batch）的数据时，DataLoader 会调用 Dataset 类中的 __getitem__ 方法来获取每个样本。   
    def __getitem__(self, index):
        #1-1 load text
        text = str(self.texts[index])# 1-1 加载当前索引的原始文本（从之前存储的self.texts列表中获取）             
        
        #1-2 tokenize text# 1-2 文本分词（使用预训练RoBERTa分词器，默认配置）
        tokenized_text = self.tokenizer(
                text,            
                max_length = 96,                                
                padding = "max_length",     # Pad to the specified max_length. # 不足max_length时填充（用[PAD]标记）
                truncation = True,          # Truncate to the specified max_length.  # 超过max_length时截断（避免输入维度不一致）
                add_special_tokens = True,  # Whether to insert [CLS], [SEP], <s>, etc.   # 插入特殊标记（如[CLS]句首标记、[SEP]句尾标记）   
                return_attention_mask = True   # 返回注意力掩码（标记有效文本位置，屏蔽填充位）         
            )  #注意力掩码：return_attention_mask=True生成文本掩码（有效位置为 1，填充位置为 0），
        #后续模型（如 TransformerEncoder）会通过掩码屏蔽无效填充，避免干扰注意力计算（多模态融合的关键步骤）。
        
        #2-1 load audio
        #sound,_ = torchaudio.load(self.audio_file_paths[index])# 2-1 加载音频文件（从之前存储的音频路径列表中获取，返回音频张量和采样率）
        try:
            sound, _ = torchaudio.load(self.audio_file_paths[index])
        except Exception as e:
            print(f"[WARN] Failed to decode audio, use silence instead: {self.audio_file_paths[index]} ({e})")
            sound = torch.zeros(1, 16000)
        soundData = torch.mean(sound, dim=0, keepdim=False)# 音频降维：按通道维度（dim=0）取平均，转为单通道音频（避免多通道数据冗余）

        #2-2 extract audio features
        # 2-2 提取音频特征（使用Wav2Vec2FeatureExtractor，音频特征编码工具）
        # 步骤1：将PyTorch张量转为NumPy数组（适配特征提取器输入要求）
        soundData_cpu = soundData.cpu().numpy()
        # 步骤2：提取特征（统一采样率、长度，生成注意力掩码）
        features = self.feature_extractor(soundData_cpu, sampling_rate=16000, max_length=96000,return_attention_mask=True,truncation=True, padding="max_length")
        #audio_features = torch.tensor(np.array(features['input_values']), dtype=torch.float32).squeeze()
        #audio_masks = torch.tensor(np.array(features['attention_mask']), dtype=torch.long).squeeze()
        # 音频特征格式转换：NumPy数组→PyTorch张量（适配模型输入）
        audio_features = torch.tensor(features['input_values'], dtype=torch.float32).squeeze()
        # 音频掩码格式转换：NumPy数组→PyTorch张量（屏蔽无效填充位）
        audio_masks = torch.tensor(features['attention_mask'], dtype=torch.long).squeeze()

        # 3-1 vision# 3-1 加载当前索引的视觉原始特征（从之前存储的self.vision_features列表中获取）
        vision_features = self.vision_features[index]
        vision_masks = self.vision_masks[index]# 3-2 加载视觉掩码（从之前生成的self.vision_masks列表中获取，标记有效视觉帧）

        # 4 return
        return { #使用 RoBERTa 分词器 对文本进行分词、截断、填充，并生成文本的 token IDs 和注意力掩码（attention_mask）
                "text_tokens": torch.tensor(tokenized_text["input_ids"], dtype=torch.long),
                "text_masks": torch.tensor(tokenized_text["attention_mask"], dtype=torch.long),
                # 加载音频文件并将其转换为单通道音频（如果原始音频有多个通道）。然后使用 Wav2Vec2FeatureExtractor 提取音频特征，并生成对应的注意力掩码。
                "audio_inputs": audio_features,
                "audio_masks": audio_masks,
                # 从预存的视觉特征列表 self.vision_features 中获取对应的视觉特征，可能是某些面部动作单元（AU）特征或其他与视觉相关的特征。
                "vision_features": torch.Tensor(vision_features),
                "vision_masks": torch.Tensor(vision_masks),
                # labels# 标签：情感得分（回归任务的目标）
                "targets": torch.tensor(self.targets_M[index], dtype=torch.float),
                "missing_mode": self.get_missing_mode(), #模态缺失标记：生成当前样本的缺失模式（核心需求）
                'index': index,# 辅助信息：样本索引与ID（用于日志记录、结果追溯）
                'id': self.ids[index],
                }
    

def MMDataLoader(args):

    datasets = {#datasets 字典，其中包含三种数据集：训练集（train）、验证集（valid）和测试集（test）。
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test')
    }

    if 'seq_lens' in args:#如果 args 中包含 seq_lens 参数（用于表示序列的最大长度）
        args.seq_lens = datasets['train'].get_seq_len() #则调用 datasets['train']（训练数据集）对象的 get_seq_len() 方法来获取训练集的序列长度。
    #使用 Python 字典推导式（dict comprehension）创建一个 dataLoader 字典，字典的键是 datasets 中的 'train', 'valid', 'test'。
    dataLoader = {#将数据集分批次加载，支持并行加载
        ds: DataLoader(datasets[ds],
                       batch_size=args.batch_size,
                       num_workers=args.num_workers,
                       shuffle=True)
        for ds in datasets.keys()
    }
    
    return dataLoader
