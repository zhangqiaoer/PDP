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
#from data.load_data_sims import MMDataLoaderSIMS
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

def run(args):
    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)

    if args.exp_tag != '':
     tag = f'-{args.exp_tag}'
    else:
     tag = ''
    args.model_save_path = os.path.join(args.model_save_dir,\
                                        f'{args.mmBaseModelName}-{args.datasetName}-{args.train_mode}{tag}.pth')
    
    if (args.gpu_ids is None or len(args.gpu_ids)==0) and torch.cuda.is_available():
        # load free-most gpu
        pynvml.nvmlInit()
        dst_gpu_id, min_mem_used = 0, 1e16
        for g_id in [0, 1, 2, 3]:
            handle = pynvml.nvmlDeviceGetHandleByIndex(g_id)
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used = meminfo.used
            if mem_used < min_mem_used:
                min_mem_used = mem_used
                dst_gpu_id = g_id
        print(f'Find gpu: {dst_gpu_id}, use memory: {min_mem_used}!')
        logger.info(f'Find gpu: {dst_gpu_id}, with memory: {min_mem_used} left!')
        args.gpu_ids = [dst_gpu_id]
    # device
    using_cuda = len(args.gpu_ids) > 0 and torch.cuda.is_available()
    logger.info("Let's use %d GPUs!" % len(args.gpu_ids))#输出日志信息，打印将要使用的 GPU 数量。
    device = torch.device('cuda:%d' % int(args.gpu_ids[0]) if using_cuda else 'cpu')
    args.device = device
    # data
    ### sims
    # dataloader = MMDataLoaderSIMS(args) # sims
    ### mosi mosei
    dataloader = MMDataLoader(args) # mosi mosei
    #'mm_base':  MMModel_03_VA    #加上Video_model得到mosi-aV.pth
    model =  AMIOBase(args).to(device) #单独训练Base Model
    #model =  AMIOChange(args).to(device) #单独训Prompt Model

    def count_parameters(model):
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
    atio = ATIO().getTrain(args)
    # do train
    atio.do_train(model, dataloader)
    # load pretrained model
    assert os.path.exists(args.model_save_path)
    model.load_state_dict(torch.load(args.model_save_path))
    model.to(device)

    # do test
    if args.tune_mode:
        # using valid dataset to debug hyper parameters
        results = atio.do_test(model, dataloader['valid'], mode="VALID")
    else:
        results = atio.do_test(model, dataloader['test'], mode="TEST")

    del model
    torch.cuda.empty_cache()
    gc.collect()

    return results

def run_tune(args, tune_times=50):
    args.res_save_dir = os.path.join(args.res_save_dir, 'tunes')
    init_args = args
    has_debuged = [] # save used paras
    save_file_path = os.path.join(args.res_save_dir, \
                                f'{args.datasetName}-{args.mmBaseModelName}-{args.train_mode}-tune.csv')
    if not os.path.exists(os.path.dirname(save_file_path)):
        os.makedirs(os.path.dirname(save_file_path))
    
    for i in range(tune_times):
        # load free-most gpus
        pynvml.nvmlInit()
        # cancel random seed
        setup_seed(int(time.time()))
        args = init_args
        config = ConfigTune(args)
        args = config.get_config()
        print(args)
        # print debugging params
        logger.info("#"*40 + '%s-(%d/%d)' %(args.mmBaseModelName, i+1, tune_times) + '#'*40)
        for k,v in args.items():
            if k in args.d_paras:
                logger.info(k + ':' + str(v))
        logger.info("#"*90)
        logger.info('Start running %s...' %(args.mmBaseModelName))
        # restore existed paras
        if i == 0 and os.path.exists(save_file_path):
            df = pd.read_csv(save_file_path)
            for i in range(len(df)):
                has_debuged.append([df.loc[i,k] for k in args.d_paras])
        # check paras
        cur_paras = [args[v] for v in args.d_paras]
        if cur_paras in has_debuged:
            logger.info('These paras have been used!')
            time.sleep(3)
            continue
        has_debuged.append(cur_paras)
        results = []
        for j, seed in enumerate([1111]):
            args.cur_time = j + 1
            setup_seed(seed)
            results.append(run(args))
        # save results to csv
        logger.info('Start saving results...')
        if os.path.exists(save_file_path):
            df = pd.read_csv(save_file_path)
        else:
            df = pd.DataFrame(columns = [k for k in args.d_paras] + [k for k in results[0].keys()])
        # stat results
        tmp = [args[c] for c in args.d_paras]
        for col in results[0].keys():
            values = [r[col] for r in results]
            tmp.append(round(sum(values) * 100 / len(values), 2))

        df.loc[len(df)] = tmp
        df.to_csv(save_file_path, index=None)
        logger.info('Results are saved to %s...' %(save_file_path))

def run_normal(args):
    args.res_save_dir = os.path.join(args.res_save_dir, 'normals')
    init_args = args
    model_results = []
    seeds = args.seeds
    # run results
    for i, seed in enumerate(seeds):# 遍历所有随机种子（seeds：常用[1111, 2222, 3333]等，验证随机性对结果的影响）
        args = init_args
        # load config
        if args.train_mode == "regression":
            config = ConfigRegression(args)
        args = config.get_config()
        setup_seed(seed)
        args.seed = seed
        logger.info('Start running %s...' %(args.mmBaseModelName))
        logger.info(args)#输出参数信息
        # runnning
        args.cur_time = i+1 # 记录当前是第i+1轮种子实验（用于日志区分不同轮次）
        test_results = run(args)
        # restore results
        model_results.append(test_results)

    criterions = list(model_results[0].keys())# 提取评估指标名称
    # load other results
    save_path = os.path.join(args.res_save_dir, \
                        f'{args.datasetName}-{args.train_mode}.csv')# 定义结果保存路径（CSV文件：按“数据集-训练模式”命名，如“MOSI-regression.csv”）
    if not os.path.exists(args.res_save_dir):
        os.makedirs(args.res_save_dir)
    if os.path.exists(save_path):
        df = pd.read_csv(save_path)
    else:# 加载已有CSV文件（若存在）或初始化新DataFrame（用于存储所有模型的结果）
        df = pd.DataFrame(columns=["Model"] + criterions)
    # save results
    res = [args.mmBaseModelName]# 初始化当前模型的结果列表：第一个元素为模型名称（
    for c in criterions:
        values = [r[c] for r in model_results]# 提取当前指标在所有种子下的结果
        mean = round(np.mean(values)*100, 2)  # 计算均值（保留2位小数，乘以100转为百分比格式，如72.14%）
        std = round(np.std(values)*100, 2)# 计算标准差（保留2位小数，反映结果稳定性，如0.12%）
        res.append((mean, std)) # 将“均值+标准差”作为元组加入结果列表（通常用“均值±标准差”表示结果）
    df.loc[len(df)] = res# 将当前模型的结果添加到DataFrame的最后一行
    df.to_csv(save_path, index=None)# 将更新后的DataFrame保存为CSV文件（覆盖原文件，确保最新结果）
    logger.info('Results are added to %s...' %(save_path))# 打印日志：告知用户结果已保存及保存路径

def set_log(args):
    # log_filename = f'logs/{args.mmBaseModelName}-{args.datasetName}.log'
    os.makedirs(os.path.join(PROJECT_ROOT, 'logs'), exist_ok=True)
    log_file_path = os.path.join(PROJECT_ROOT, 'logs', f'{args.mmBaseModelName}-{args.datasetName}.log')
    # set logging MSA/Self-MM/
    logger = logging.getLogger() #创建了一个日志记录器对象
    logger.setLevel(logging.DEBUG)#设置日志记录器的日志级别为 DEBUG，这意味着记录所有级别（DEBUG、INFO、WARNING、ERROR、CRITICAL）的日志

    for ph in logger.handlers:
        logger.removeHandler(ph)#遍历所有处理程序并将其移除。这个步骤通常用于清理已经添加的日志处理程序，确保不重复添加处理程序。
    # add FileHandler to log file#条目的格式为：时间戳、日志级别、日志消息
    formatter_file = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_file_path)#将日志输出到指定的文件 log_file_path
    fh.setLevel(logging.DEBUG)#设置此文件处理程序的日志级别为 DEBUG
    fh.setFormatter(formatter_file)#将日志格式应用到文件处理程序
    logger.addHandler(fh)#将文件处理程序添加到日志记录器
    # add StreamHandler to terminal outputs
    formatter_stream = logging.Formatter('%(message)s')#置日志格式为仅输出日志消息 %(message)s，即日志记录时不包括时间戳和日志级别
    ch = logging.StreamHandler()#将日志输出到终端（控制台）
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter_stream)
    logger.addHandler(ch)#将终端处理程序添加到日志记录器
    return logger#回配置好的日志记录器 logger，这个 logger 已经具备了将日志输出到文件和终端的能力。

def parse_args():
    parser = argparse.ArgumentParser()#解析命令行参数并将结果存储在 args 中
    parser.add_argument('--is_tune', type=bool, default=False,
                        help='tune parameters ?') #False -->
    parser.add_argument('--full_data', type=bool, default=True,
                        help='full data or not') #False -->true
    parser.add_argument('--incomplete_data_rate', type=float, default=0,
                        help='incomplete data rate')
    parser.add_argument('--train_mode', type=str, default="regression",
                        help='regression / classification')
    parser.add_argument('--promptModelName', type=str, default='mm_prompt',
                        help='support mm_prompt')
    parser.add_argument('--mmBaseModelName', type=str, default='mm_base',
                        help='support mm_base')
    parser.add_argument('--modelName', type=str, default='self_mm',
                        help='support self_mm')
    parser.add_argument('--datasetName', type=str, default='mosi',
                        help='support mosi/mosei/sims')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='num workers of loading data')
    parser.add_argument('--model_save_dir', type=str, default=os.path.join(RESULTS_ROOT, 'modelsBase'),
                        help='path to save results.')
    parser.add_argument('--res_save_dir', type=str, default=os.path.join(RESULTS_ROOT, 'resultsBase'),
                        help='path to save results.')
    parser.add_argument('--gpu_ids', type=list, default=None,
                        help='indicates the gpus will be used. If none, the most-free gpu will be used!')
    # transformer
    parser.add_argument('--layers', type=int, default=5, help='transformer layers')#8 5 3
    parser.add_argument(
        "--num_heads",
          type=int,
          default=5,
          help="number of heads for the transformer network")
    parser.add_argument( "--attn_mask", action="store_false", help="use attention mask for Transformer")
    # Dropouts
    parser.add_argument("--attn_dropout", type=float, default=0.1, help="attention dropout")
    parser.add_argument( "--attn_dropout_a", type=float, default=0.1, help="attention dropout (for audio)")
    parser.add_argument("--attn_dropout_v", type=float, default=0.1, help="attention dropout (for visual)")#0.1
    parser.add_argument("--relu_dropout", type=float, default=0.1, help="relu dropout")
    parser.add_argument("--embed_dropout", type=float, default=0.2, help="embedding dropout")# 0.25
    parser.add_argument("--res_dropout", type=float, default=0.1, help="residual block dropout")


    parser.add_argument('--exp_tag', type=str, default='aV', help='extra tag for model naming')# nV aV 等

    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    logger = set_log(args)
    #for data_name in ['sims', 'mosi', 'mosei']:
    for data_name in ['mosi']:
        args.datasetName = data_name
        #args.seeds = [1111,1112, 1113, 1114, 1115]
        args.seeds = [1111]
        if args.is_tune:
            run_tune(args, tune_times=50)
        else:
            run_normal(args)
