import os
import gc
import time
import random
import logging
import argparse

import numpy as np
import pandas as pd
import torch

from models.AMIOChangeMS import AMIOChangeMS
from trains.multiTask.MMPromptModel import MMPromptModel
from data.load_data import MMDataLoader
from config.config_regression import ConfigRegression
from config.paths import PROJECT_ROOT, RESULTS_ROOT


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
logger = logging.getLogger("MSA")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--is_tune", type=bool, default=False)
    parser.add_argument("--full_data", type=bool, default=False)
    parser.add_argument("--incomplete_data_rate", type=float, default=1.0)
    parser.add_argument("--missing_mode", type=int, default=-1)
    parser.add_argument("--train_mode", type=str, default="regression")
    parser.add_argument("--promptModelName", type=str, default="mm_ms")
    parser.add_argument("--mmBaseModelName", type=str, default="mm_base")
    parser.add_argument("--modelName", type=str, default="self_mm")
    parser.add_argument("--datasetName", type=str, default="mosei")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--teacherModel_save_path",
        type=str,
        default=os.path.join(RESULTS_ROOT, 'modelsBase', 'mm_base-mosei-regression-me.pth'),
    )
    parser.add_argument("--model_save_dir", type=str, default=os.path.join(RESULTS_ROOT, 'modelsMS'))
    parser.add_argument("--res_save_dir", type=str, default=os.path.join(RESULTS_ROOT, 'resultsMS'))
    parser.add_argument("--gpu_ids", type=int, nargs="*", default=[0])
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--num_heads", type=int, default=5)
    parser.add_argument("--attn_mask", action="store_false")
    parser.add_argument("--attn_dropout", type=float, default=0.1)
    parser.add_argument("--attn_dropout_a", type=float, default=0.1)
    parser.add_argument("--attn_dropout_v", type=float, default=0.1)
    parser.add_argument("--relu_dropout", type=float, default=0.1)
    parser.add_argument("--embed_dropout", type=float, default=0.2)
    parser.add_argument("--res_dropout", type=float, default=0.1)
    return parser.parse_args()


def set_log(args):
    os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)
    log_file_path = os.path.join(PROJECT_ROOT, "logs", f"{args.promptModelName}-{args.datasetName}.log")
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers:
        logger.removeHandler(handler)

    formatter_file = logging.Formatter("%(asctime)s:%(levelname)s:%(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter_file)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)
    return logger


def run(args):
    args.res_save_dir = os.path.join(args.res_save_dir, "normals")
    if args.train_mode == "regression":
        args = ConfigRegression(args).get_config()

    setup_seed(args.seed)
    using_cuda = len(args.gpu_ids) > 0 and torch.cuda.is_available()
    args.device = torch.device(f"cuda:{int(args.gpu_ids[0])}" if using_cuda else "cpu")

    logger.info("Start running %s...", args.promptModelName)
    logger.info(args)

    dataloader = MMDataLoader(args)
    model = AMIOChangeMS(args).to(args.device)
    checkpoint = torch.load(args.teacherModel_save_path, map_location=args.device)
    model.load_state_dict(checkpoint, strict=False)
    os.makedirs(args.model_save_dir, exist_ok=True)
    args.model_save_path = os.path.join(
        args.model_save_dir, f"{args.promptModelName}-{args.datasetName}-{args.train_mode}.pth"
    )
    torch.save(model.cpu().state_dict(), args.model_save_path)
    model.to(args.device)
    logger.info("Saved MS checkpoint to %s", args.model_save_path)

    trainer = MMPromptModel(args)
    results = trainer.do_test(model, dataloader["test"], mode="TEST")

    os.makedirs(args.res_save_dir, exist_ok=True)
    save_path = os.path.join(args.res_save_dir, f"{args.datasetName}-{args.train_mode}.csv")
    if os.path.exists(save_path):
        df = pd.read_csv(save_path)
    else:
        df = pd.DataFrame(columns=["Model"] + list(results.keys()))

    row = [args.promptModelName + "1.0 all"]
    for key in results.keys():
        row.append((round(results[key] * 100, 2), 0.0))
    df.loc[len(df)] = row
    df.to_csv(save_path, index=None)
    logger.info("Results are added to %s...", save_path)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return results


if __name__ == "__main__":
    args = parse_args()
    args.promptModelName = "mm_ms"
    args.datasetName = "mosei"
    args.seed = 1111
    set_log(args)
    run(args)
