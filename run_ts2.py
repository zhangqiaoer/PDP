import os
import gc
import time
import random
import torch
import pynvml
import logging
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

from models.AMIOBase import AMIOBase
from models.AMIOChange import AMIOChange
from trains.ATIO import ATIO
from data.load_data import MMDataLoader
from config.config_tune import ConfigTune
from config.config_regression import ConfigRegression
from config.paths import PROJECT_ROOT, RESULTS_ROOT

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def transfer_model(new_model, pretrained):
    model_dict = torch.load(pretrained)
    pretrain_dict = model_dict
    new_dict = new_model.state_dict()
    
    state_dict = {}
    for k, v in pretrain_dict.items():
        if k in new_dict.keys() and k not in [#当新模型中也存在相同名称的参数（k in new_dict.keys()），并且该参数不在排除列表中时，才将该参数的权重加入到新的字典 state_dict 中
              
            "Model.post_text_layer_1.weight",
            "Model.post_text_layer_2.weight",
            "Model.post_text_layer_3.weight",
            "Model.post_text_layer_1.bias",
            "Model.post_text_layer_2.bias",
            "Model.post_text_layer_3.bias",

            "Model.post_audio_layer_1.weight",
            "Model.post_audio_layer_2.weight",
            "Model.post_audio_layer_3.weight",
            "Model.post_audio_layer_1.bias",
            "Model.post_audio_layer_2.bias",
            "Model.post_audio_layer_3.bias",

            "Model.post_video_layer_1.weight",
            "Model.post_video_layer_2.weight",
            "Model.post_video_layer_3.weight",
            "Model.post_video_layer_1.bias",
            "Model.post_video_layer_2.bias",
            "Model.post_video_layer_3.bias",
            
            "Model.post_fusion_layer_1.weight",
            "Model.post_fusion_layer_2.weight",
            "Model.post_fusion_layer_3.weight",
            "Model.post_fusion_layer_1.bias",
            "Model.post_fusion_layer_2.bias",
            "Model.post_fusion_layer_3.bias",
            
            "Model.proj_l.weight",
            "Model.proj_a.weight",
            "Model.proj_v.weight",
            "Model.out_layer.weight",
            "Model.out_layer.bias",
        ]:
            state_dict[k] = v
        else:
            print("Missing key(s) in state_dict :{}".format(k))
    new_dict.update(state_dict)#将 state_dict 中的参数更新到 new_dict 中
    new_model.load_state_dict(new_dict)#将这些参数加载到新模型中，完成预训练权重的迁移。

    for name, param in new_model.named_parameters():#冻结所有在预训练中存在，但不包括下述参数#遍历新模型的所有参数
        if name in pretrain_dict.keys() and name not in [#如果该参数在预训练模型中也存在，并且不在排除列表中，则将 param.requires_grad 设置为 False，冻结该参数。

            "Model.post_text_layer_1.weight",
            "Model.post_text_layer_2.weight",
            "Model.post_text_layer_3.weight",
            "Model.post_text_layer_1.bias",
            "Model.post_text_layer_2.bias",
            "Model.post_text_layer_3.bias",

            "Model.post_audio_layer_1.weight",
            "Model.post_audio_layer_2.weight",
            "Model.post_audio_layer_3.weight",
            "Model.post_audio_layer_1.bias",
            "Model.post_audio_layer_2.bias",
            "Model.post_audio_layer_3.bias",

            "Model.post_video_layer_1.weight",
            "Model.post_video_layer_2.weight",
            "Model.post_video_layer_3.weight",
            "Model.post_video_layer_1.bias",
            "Model.post_video_layer_2.bias",
            "Model.post_video_layer_3.bias",

            "Model.post_fusion_layer_1.weight",
            "Model.post_fusion_layer_2.weight",
            "Model.post_fusion_layer_3.weight",
            "Model.post_fusion_layer_1.bias",
            "Model.post_fusion_layer_2.bias",
            "Model.post_fusion_layer_3.bias",
           
            "Model.proj_l.weight",
            "Model.proj_a.weight",
            "Model.proj_v.weight",
            "Model.out_layer.weight",
            "Model.out_layer.bias",

        ]:
            param.requires_grad = False#这意味着这些参数在训练过程中不会被更新

    MICM_params = [
        "cross_modal_attn_l",
        "cross_modal_attn_a",
        "cross_modal_attn_v", 
        "ffn_l",
        "ffn_a",
        "ffn_v"]   
    MLP_params = ["avp_t","tvp_a","tap_v","vp_t","vp_a","ap_t","ap_v","tp_a","tp_v"]
    InversionNetwork_params = ["inversion_t", "inversion_a", "inversion_v"]
    modality_params = ["data2vec_model","video_model","text_model"]
    MULT_params = ["trans_l_mem", "trans_a_mem", "trans_v_mem",
                   "trans_l_with_a","trans_l_with_v",
                   "trans_a_with_l","trans_a_with_v",
                   "trans_v_with_l","trans_v_with_a",]

    # for name, module in new_model.named_modules():确定哪些特定的层或模块在迁移学习时应该是可训练的
    #     if any(keyword in name for keyword in  ["data2vec_model"]):
    #         for param in module.parameters():
    #              param.requires_grad = True

    #     # if any(keyword in name for keyword in  MULT_params):
    #     #     for param in module.parameters():
    #     #         param.requires_grad = True
       
    #     # if  name in MICM_params:
    #     #         param.requires_grad = True

    return new_model


def run(args):
    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)
    args.model_save_path = os.path.join(args.model_save_dir,\
                                        f'{args.promptModelName}-{args.datasetName}-{args.train_mode}.pth')#.pth 后缀表示 PyTorch 模型文件。
    
    if len(args.gpu_ids) == 0 and torch.cuda.is_available():#如果 args.gpu_ids 为空（表示没有指定 GPU）并且系统支持 CUDA（torch.cuda.is_available()），则使用 pynvml 库来初始化 NVIDIA GPU 管理。
        # load free-most gpu
        pynvml.nvmlInit()
        dst_gpu_id, min_mem_used = 0, 1e16
        for g_id in [0, 1, 2, 3]:#查询每个 GPU 的内存使用情况，选择内存最少的 GPU。
            handle = pynvml.nvmlDeviceGetHandleByIndex(g_id)
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used = meminfo.used
            if mem_used < min_mem_used:
                min_mem_used = mem_used
                dst_gpu_id = g_id
        print(f'Find gpu: {dst_gpu_id}, use memory: {min_mem_used}!')
        logger.info(f'Find gpu: {dst_gpu_id}, with memory: {min_mem_used} left!')
        args.gpu_ids.append(dst_gpu_id)#找到最合适的 GPU 后，将该 GPU 的 ID (dst_gpu_id) 添加到 args.gpu_ids 列表中，表示选择该 GPU 来进行训练
    # device
    using_cuda = len(args.gpu_ids) > 0 and torch.cuda.is_available()#如果 args.gpu_ids 不为空且 CUDA 可用（即有 GPU 可用），则设置 using_cuda = True。
    logger.info("Let's use %d GPUs!" % len(args.gpu_ids))#输出日志信息，打印将要使用的 GPU 数量。
    device = torch.device('cuda:%d' % int(args.gpu_ids[0]) if using_cuda else 'cpu')#根据是否使用 GPU，设置设备为 cuda（使用指定 GPU）或 cpu（使用 CPU）。
    args.device = device
    # data
    # dataloader = MMDataLoaderSIMS(args) # sims
    
    dataloader = MMDataLoader(args) # mosi mosei加载数据集
    
    # model 
    ###1--Student Model参数冻结 && Teacher Model权重赋值Student model
    model = AMIOChange(args).to(device)#最终要训练的模型
    modelBase = AMIOBase(args).to(device)#教师模型
    checkpoint = torch.load(args.teacherModel_save_path, map_location=args.device)#加载预训练的教师模型权重
    modelBase.load_state_dict(checkpoint)#将预训练权重加载到 modelBase
    model = transfer_model(model, args.teacherModel_save_path)#冻结参数#将教师模型的权重转移到学生模型，并冻结学生模型的部分参数。用于知识蒸馏（Teacher-Student模型）

    def count_parameters(model):#遍历模型的所有参数，统计哪些参数是可训练的（p.requires_grad），并计算它们的总数量。
        answer = 0
        for p in model.parameters():
            if p.requires_grad:
                answer += p.numel()
                # print(p)
        return answer
    logger.info(f'The model has {count_parameters(model)} trainable parameters')#打印参数数量
    # using multiple gpus
    # if using_cuda and len(args.gpu_ids) > 1:
    #     model = torch.nn.DataParallel(model,
    #                                   device_ids=args.gpu_ids,
    #                                   output_device=args.gpu_ids[0])
    atio = ATIO().getTrain(args)#通过 getTrain(args) 获取训练配置
    # do train
    atio.do_train(model, modelBase, dataloader)#调用 ATIO 类的 do_train 方法来训练模型，传入模型 model（学生模型）和 modelBase（教师模型），以及 dataloader（数据加载器）。
    # load pretrained model
    assert os.path.exists(args.model_save_path)
    model.load_state_dict(torch.load(args.model_save_path))#训练完成后，使用 torch.load 从指定路径加载训练好的模型权重，并将其加载到模型中。
    model.to(device)#模型转移到相应的设备

    # do test
    if args.tune_mode:
        # using valid dataset to debug hyper parameters#如果启用了 tune_mode，则在验证集（dataloader['valid']）上进行测试，通常用于超参数调优
        results = atio.do_test(model, dataloader['valid'], mode="VALID")
    else:
        #results_val = atio.do_test(model, dataloader['valid'], mode="VALID")#否则，在测试集（dataloader['test']）上进行评估，得到最终的测试结果
        results = atio.do_test(model, dataloader['test'], mode="TEST")

    del model
    torch.cuda.empty_cache()
    gc.collect()#删除模型对象，清空 GPU 缓存，释放占用的 GPU 内存，调用 gc.collect() 进行垃圾回收，确保不浪费内存。

    return results

def run_tune(args, tune_times=50):#指定进行超参数调优的次数，默认值为50次
    args.res_save_dir = os.path.join(args.res_save_dir, 'tunes')
    init_args = args
    has_debuged = [] # save used paras
    save_file_path = os.path.join(args.res_save_dir, \
                                f'{args.datasetName}-{args.promptModelName}-{args.train_mode}-tune.csv')#保存调优结果的 CSV 文件路径
    if not os.path.exists(os.path.dirname(save_file_path)):
        os.makedirs(os.path.dirname(save_file_path))
    
    for i in range(tune_times):#控制调优的次数。每次迭代都会尝试不同的参数配置
        # load free-most gpus
        pynvml.nvmlInit()#pynvml（NVIDIA Management Library）初始化 GPU，用于检测和选择空闲的 GPU 进行计算。
        # cancel random seed
        setup_seed(int(time.time()))#setup_seed() 方法，确保每次实验的结果可以复现
        args = init_args
        config = ConfigTune(args)#用于调整和配置新的超参数
        args = config.get_config()
        print(args)
        # print debugging params#记录当前实验的配置和进度，并将调优参数写入日志文件
        logger.info("#"*40 + '%s-(%d/%d)' %(args.promptModelName, i+1, tune_times) + '#'*40)
        for k,v in args.items():
            if k in args.d_paras:
                logger.info(k + ':' + str(v))
        logger.info("#"*90)
        logger.info('Start running %s...' %(args.promptModelName))
        # restore existed paras如果这是第一次运行，检查是否存在调优结果的 CSV 文件。如果文件存在，就加载 CSV 文件并将已调优的参数组合添加到 has_debuged 列表中，避免重复使用这些参数
        if i == 0 and os.path.exists(save_file_path):
            df = pd.read_csv(save_file_path)
            for i in range(len(df)):
                has_debuged.append([df.loc[i,k] for k in args.d_paras])
        # check paras
        cur_paras = [args[v] for v in args.d_paras]
        if cur_paras in has_debuged:#根据当前的参数组合检查是否已经在之前的实验中使用过。如果已经使用过，就跳过当前的实验。
            logger.info('These paras have been used!')
            time.sleep(3)
            continue
        has_debuged.append(cur_paras)
        results = []
        for j, seed in enumerate([1111]):
            args.cur_time = j + 1
            setup_seed(seed)#eed 是确保每次训练时使用不同的随机种子，以增加结果的多样性。
            results.append(run(args))
        # save results to csv
        logger.info('Start saving results...')
        if os.path.exists(save_file_path):
            df = pd.read_csv(save_file_path)
        else:#如果 CSV 文件已经存在，就加载它。如果不存在，则创建一个新的 DataFrame，并初始化列名。
            df = pd.DataFrame(columns = [k for k in args.d_paras] + [k for k in results[0].keys()])
        # stat results
        tmp = [args[c] for c in args.d_paras]
        for col in results[0].keys():
            values = [r[col] for r in results]#遍历 results[0].keys()，将每个结果列的值添加到 tmp 中，并计算它们的平均值。
            tmp.append(round(sum(values) * 100 / len(values), 2))# 计算均值并转换为百分比

        df.loc[len(df)] = tmp
        df.to_csv(save_file_path, index=None)
        logger.info('Results are saved to %s...' %(save_file_path))

def run_normal(args):#在常规（非调优）模式下运行模型，训练模型并评估其性能
    args.res_save_dir = os.path.join(args.res_save_dir, 'normals')
    init_args = args
    model_results = []
    seeds = args.seeds
    # run results
    for i, seed in enumerate(seeds):
        args = init_args
        # load config
        if args.train_mode == "regression":
            config = ConfigRegression(args)
        args = config.get_config()
        setup_seed(seed)
        args.seed = seed
        logger.info('Start running %s...' %(args.promptModelName))
        logger.info(args)
        # runnning
        args.cur_time = i+1#置当前训练的时间序号，标记这次实验是第几次训练
        test_results = run(args)#执行单轮种子的完整实验（调用run函数：含数据加载、学生模型训练、测试集评估，返回测试结果
        # restore results
        model_results.append(test_results)

    criterions = list(model_results[0].keys()) # 提取评估指标名称（从第一个种子的结果中获取，确保所有种子的指标一致，如['ACC-2', 'F1', 'MAE', 'Corr']
    # load other results
    save_path = os.path.join(args.res_save_dir, \
                        f'{args.datasetName}-{args.train_mode}.csv')
    if not os.path.exists(args.res_save_dir):
        os.makedirs(args.res_save_dir)
    if os.path.exists(save_path):# 9. 加载已有CSV文件（若存在）或初始化新DataFrame（用于存储所有常规模式模型的结果）
        df = pd.read_csv(save_path)
    else:
        df = pd.DataFrame(columns=["Model"] + criterions)# 初始化新DataFrame：列名为“Model”（模型名称）+ 评估指标（如ACC-2、F1），符合结果表格格式
    # save results
    res = [args.promptModelName+"1.0 all"]
    for c in criterions:# 11. 遍历每个评估指标，计算多随机种子结果的均值与标准差（
        values = [r[c] for r in model_results]#提取当前指标在所有种子下的结果（如3个种子的F1值：[72.14, 71.98, 72.30]）
        mean = round(np.mean(values)*100, 2)#计算均值（保留2位小数，乘以100转为百分比格式
        std = round(np.std(values)*100, 2)#计算标准差（保留2位小数，反映结果稳定
        res.append((mean, std))#将“均值+标准差”作为元组加入结果列表（适配CSV存储
    df.loc[len(df)] = res # 将当前模型的结果添加到DataFrame的最后一行（实现多模型结果的纵向堆叠）
    df.to_csv(save_path, index=None)#将更新后的DataFrame保存为CSV文件（覆盖原文件，确保最新结果被记录）
    logger.info('Results are added to %s...' %(save_path))

def set_log(args):
    os.makedirs(os.path.join(PROJECT_ROOT, 'logs'), exist_ok=True)
    log_file_path = os.path.join(PROJECT_ROOT, 'logs', f'{args.promptModelName}-{args.datasetName}.log')
    # set logging MSA/AA-MM/
    logger = logging.getLogger() #创建了一个日志记录器对象
    logger.setLevel(logging.DEBUG)#设置日志记录器的日志级别为 DEBUG，这意味着记录所有级别（DEBUG、INFO、WARNING、ERROR、CRITICAL）的日志

    for ph in logger.handlers:
        logger.removeHandler(ph)#遍历所有处理程序并将其移除。这个步骤通常用于清理已经添加的日志处理程序，确保不重复添加处理程序。
    # add FileHandler to log file
    formatter_file = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S')#志条目的格式为：时间戳、日志级别、日志消息
    fh = logging.FileHandler(log_file_path)#将日志输出到指定的文件 log_file_path
    fh.setLevel(logging.DEBUG)#设置此文件处理程序的日志级别为 DEBUG
    fh.setFormatter(formatter_file)#将日志格式应用到文件处理程序
    logger.addHandler(fh)#将文件处理程序添加到日志记录器
    # add StreamHandler to terminal outputs
    formatter_stream = logging.Formatter('%(message)s')#置日志格式为仅输出日志消息 %(message)s，即日志记录时不包括时间戳和日志级别。
    ch = logging.StreamHandler()#将日志输出到终端（控制台）
    ch.setLevel(logging.DEBUG)#设置此终端处理程序的日志级别为 DEBUG，这意味着它会记录所有级别的日志。
    ch.setFormatter(formatter_stream)#将日志格式应用到终端处理程序
    logger.addHandler(ch)#将终端处理程序添加到日志记录器
    return logger#回配置好的日志记录器 logger，这个 logger 已经具备了将日志输出到文件和终端的能力。

def parse_args():#解析命令行参数并将结果存储在 args 中
    parser = argparse.ArgumentParser()
    parser.add_argument('--is_tune', type=bool, default=False,
                        help='tune parameters ?') # False 
    parser.add_argument('--full_data', type=bool, default=False,
                        help='full data or not') # False -->true
    parser.add_argument('--incomplete_data_rate', type=float, default=1.0, #0.7
                        help='incomplete data rate') # 0.7
    parser.add_argument('--missing_mode', type=int, default=-1,
                        help='fixed missing mode: -1=random, 0-5=specific missing type, 6=full modalities')
    parser.add_argument('--train_mode', type=str, default="regression",
                        help='regression / classification')
    parser.add_argument('--promptModelName', type=str, default='mm_prompt',
                        help='support mm_prompt')
    parser.add_argument('--mmBaseModelName', type=str, default='mm_base',
                        help='support mm_base')
    parser.add_argument('--modelName', type=str, default='self_mm',
                        help='support self_mm')
    parser.add_argument('--datasetName', type=str, default='mosei',
                        help='support mosi/mosei/sims')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='num workers of loading data')
    parser.add_argument('--teacherModel_save_dir', type=str, default=os.path.join(RESULTS_ROOT, 'modelsBase'),
                        help='path to save results.')
    parser.add_argument('--teacherModel_save_path', type=str, default=os.path.join(RESULTS_ROOT, 'modelsBase', 'mm_base-mosei-regression-me.pth'),
                        help='path to save results.')
    parser.add_argument('--model_save_dir', type=str, default=os.path.join(RESULTS_ROOT, 'models'),
                        help='path to save results.')
    parser.add_argument('--res_save_dir', type=str, default=os.path.join(RESULTS_ROOT, 'results'),
                        help='path to save results.')
    parser.add_argument('--gpu_ids', type=list, default=[],#0 1
                        help='indicates the gpus will be used. If none, the most-free gpu will be used!')
    # transformer
    parser.add_argument('--layers', type=int, default=5, help='transformer layers')
    parser.add_argument(
        "--num_heads",
          type=int,
          default=5,
          help="number of heads for the transformer network")#sims 5; mosi:5
    parser.add_argument( "--attn_mask", action="store_false", help="use attention mask for Transformer")
    # Dropouts
    parser.add_argument("--attn_dropout", type=float, default=0.1, help="attention dropout")
    parser.add_argument( "--attn_dropout_a", type=float, default=0.1, help="attention dropout (for audio)")
    parser.add_argument("--attn_dropout_v", type=float, default=0.1, help="attention dropout (for visual)")
    parser.add_argument("--relu_dropout", type=float, default=0.1, help="relu dropout")
    parser.add_argument("--embed_dropout", type=float, default=0.2, help="embedding dropout")# 0.25
    parser.add_argument("--res_dropout", type=float, default=0.1, help="residual block dropout")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()#args 作为一个命名空间对象，存储了用户通过命令行传递的参数值，允许程序根据这些参数来调整行为。
    logger = set_log(args)
    #for data_name in ['sims', 'mosi', 'mosei']:
    for data_name in [args.datasetName]:
        args.datasetName = data_name
        #args.seeds = [1111,1112, 1113, 1114, 1115]
        args.seeds = [1111]#1111
        if args.is_tune:
            run_tune(args, tune_times=50)
        else:
            run_normal(args)
