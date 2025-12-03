from dotenv import load_dotenv
load_dotenv()

import os
import random
from functools import partial
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from fastai.data.all import Normalize, get_files
from fastai.metrics import DiceMulti
from fastai.vision.all import (
    Resize,
    SegmentationDataLoaders,
    imagenet_stats,
    models,
    unet_learner,
)

RANDOM_SEED = 42
VALID_PCT = 0.1
ARCH = "shufflenet_v2_x2_0"
IMG_SIZE = 256
BATCH_SIZE = 8
FINE_TUNE_ARGS = {
    "epochs": 8,
    "base_lr": 0.01,
}

DATA_DIR = Path("data").resolve()
TRAIN_DATA_DIR = DATA_DIR / "train_data"
TEST_DATA_DIR = DATA_DIR / "test_data"
MODEL_DIR = Path("models").resolve()


def get_mask_path(x, train_data_dir):
    return Path(train_data_dir) / f"{Path(x).stem}.png"


def train() -> None:
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    # Configure MLflow tracking URI and experiment
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(uri=tracking_uri)
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "pool-segmentation")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        # Log hyperparameters
        mlflow.log_params(
            {
                "random_seed": RANDOM_SEED,
                "valid_pct": VALID_PCT,
                "arch": ARCH,
                "img_size": IMG_SIZE,
                "batch_size": BATCH_SIZE,
                **{f"ft_{k}": v for k, v in FINE_TUNE_ARGS.items()},
            }
        )
        mlflow.set_tags(
            {
                "framework": "fastai",
                "task": "segmentation",
            }
        )

        data_loader = SegmentationDataLoaders.from_label_func(
            path=TRAIN_DATA_DIR,
            fnames=get_files(TRAIN_DATA_DIR, extensions=".jpg"),
            label_func=partial(get_mask_path, train_data_dir=TRAIN_DATA_DIR),
            codes=["not-pool", "pool"],
            bs=BATCH_SIZE,
            valid_pct=VALID_PCT,
            item_tfms=Resize(IMG_SIZE),
            batch_tfms=[
                Normalize.from_stats(*imagenet_stats),
            ],
        )

        model_names = [
            name
            for name in dir(models)
            if not name.startswith("_")
            and name.islower()
            and name not in ("all", "tvm", "unet", "xresnet")
        ]
        if ARCH not in model_names:
            raise ValueError(f"Unsupported model, must be one of:\n{model_names}")

        learn = unet_learner(data_loader, arch=getattr(models, ARCH), metrics=DiceMulti)

        learn.fine_tune(
            **FINE_TUNE_ARGS,
        )

        # Log number of parameters
        n_params = sum(p.numel() for p in learn.model.parameters())
        mlflow.log_param("n_params", int(n_params))

        # Log per-epoch metrics from fastai Recorder
        metric_names = [
            n
            for n in learn.recorder.metric_names
            if n and n not in ("epoch", "time", "#na#")
        ]
        for step, row in enumerate(learn.recorder.values):
            for name, value in zip(metric_names, row):
                mlflow.log_metric(name.lower(), float(value), step=step)

        # Final validation metrics
        results = learn.validate()
        if len(results) >= 1:
            mlflow.log_metric("valid_loss", float(results[0]))
        for i, m in enumerate(learn.metrics):
            m_name = (
                getattr(m, "name", None)
                or getattr(m, "__name__", None)
                or m.__class__.__name__
            )
            if i + 1 < len(results):
                mlflow.log_metric(m_name.lower(), float(results[i + 1]))

        MODEL_DIR.mkdir(exist_ok=True)
        learn.export(fname=(MODEL_DIR / "model.pkl"))
        torch.save(learn.model, (MODEL_DIR / "model.pth"))

        pytorch_model = torch.load((MODEL_DIR / "model.pth"), weights_only=False)
        pytorch_model.eval()
        pytorch_model.to("cpu")
        # Prepare input example for signature inference: NCHW float32 in [0,1]
        example_input = np.random.rand(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
        with torch.no_grad():
            example_output = pytorch_model(torch.from_numpy(example_input))
        signature = mlflow.models.signature.infer_signature(
            example_input, example_output.detach().cpu().numpy()
        )
        registered_model_name = os.environ.get(
            "MLFLOW_REGISTERED_MODEL_NAME", experiment_name
        )
        mlflow.pytorch.log_model(
            pytorch_model,
            name="model",
            registered_model_name=registered_model_name,
            input_example=example_input,
            signature=signature,
        )

        # Log model artifacts
        mlflow.log_artifact(str((MODEL_DIR / "model.pkl")), artifact_path="models")
        mlflow.log_artifact(str((MODEL_DIR / "model.pth")), artifact_path="models")


if __name__ == "__main__":
    train()
