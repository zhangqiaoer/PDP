"""Central path configuration for PDP.

All locations can be overridden with environment variables, so the code can run
on any machine without editing source files:

    PDP_DATA_ROOT        root folder of the datasets       (default: <repo>/datasets)
    PDP_PRETRAINED_ROOT  root folder of pretrained models  (default: <repo>/pretrained_models)
    PDP_RESULTS_ROOT     root folder for outputs           (default: <repo>/results)

Expected dataset layout (see README):
    $PDP_DATA_ROOT/MOSI/Processed/unaligned_50.pkl
    $PDP_DATA_ROOT/MOSEI/Processed/unaligned_50.pkl
    $PDP_DATA_ROOT/MOSEI/label.csv, wav/, ...
    $PDP_DATA_ROOT/SIMS/Processed/unaligned_39.pkl

Expected pretrained-model layout:
    $PDP_PRETRAINED_ROOT/roberta-large
    $PDP_PRETRAINED_ROOT/data2vec-audio-base
    $PDP_PRETRAINED_ROOT/chinese-roberta-wwm-ext
    $PDP_PRETRAINED_ROOT/chinese-hubert-base
    $PDP_PRETRAINED_ROOT/bert-base-uncased
    $PDP_PRETRAINED_ROOT/bert-base-chinese
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(path):
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


DATA_ROOT = _resolve(os.environ.get("PDP_DATA_ROOT", "datasets"))
PRETRAINED_ROOT = _resolve(os.environ.get("PDP_PRETRAINED_ROOT", "pretrained_models"))
RESULTS_ROOT = _resolve(os.environ.get("PDP_RESULTS_ROOT", "results"))


def dataset_dir(name):
    """Absolute path of a dataset folder, e.g. dataset_dir('MOSEI')."""
    return os.path.join(DATA_ROOT, name)


def pretrained_dir(name):
    """Absolute path of a pretrained model folder, e.g. pretrained_dir('roberta-large')."""
    return os.path.join(PRETRAINED_ROOT, name)


def result_path(*parts):
    """Absolute path inside the results folder, e.g. result_path('modelsBase', 'x.pth')."""
    return os.path.join(RESULTS_ROOT, *parts)
