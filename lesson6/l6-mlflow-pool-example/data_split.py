import shutil
from pathlib import Path

import numpy as np
from fastai.vision.all import get_files
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TEST_REGIONS = ["REGION_1"]
DATA_DIR = Path("data")
RANDOM_SEED = 42


def data_split():
    np.random.seed(RANDOM_SEED)
    img_fpaths = get_files(DATA_DIR / "pool_data" / "images", extensions=".jpg")

    train_data_dir = DATA_DIR / "train_data"
    train_data_dir.mkdir(exist_ok=True)
    test_data_dir = DATA_DIR / "test_data"
    test_data_dir.mkdir(exist_ok=True)
    for img_path in img_fpaths:
        msk_path = DATA_DIR / "pool_data" / "masks" / f"{img_path.stem}.png"
        if any(region in str(img_path) for region in TEST_REGIONS):
            logger.debug(f"Copying {img_path} to {test_data_dir}")
            shutil.copy(img_path, test_data_dir)
            shutil.copy(msk_path, test_data_dir)
        else:
            logger.debug(f"Copying {img_path} to {train_data_dir}")
            shutil.copy(img_path, train_data_dir)
            shutil.copy(msk_path, train_data_dir)

    logger.info(f"Train data size: {len(list(train_data_dir.glob('*')))}")
    logger.info(f"Test data size: {len(list(test_data_dir.glob('*')))}")


if __name__ == "__main__":
    data_split()
