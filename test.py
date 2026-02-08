import os
import warnings
warnings.filterwarnings('ignore')

import torch
from accelerate import Accelerator
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from config import Config
from data import get_test_data
from models import model_registry
from utils import seed_everything, load_checkpoint

opt = Config('config.yml')

seed_everything(opt.OPTIM.SEED)


def test():
    accelerator = Accelerator()

    model = model_registry.get(opt.MODEL.MODEL_NAME)()
    load_checkpoint(model, opt.TESTING.WEIGHT)

    # 获取 SESSION 名称，优先使用 TESTING.SESSION，如果没有则使用 MODEL.SESSION
    session_name = getattr(opt.TESTING, "SESSION", None)
    if not session_name:
        session_name = opt.MODEL.SESSION
    os.makedirs(os.path.join(opt.MODEL.MODEL_NAME, session_name), exist_ok=True)

    # Data Loader
    val_dir = os.path.join('../dataset', opt.MODEL.SESSION, 'test')
    img_options = {
        "h": opt.TRAINING.PS_H,   # 256
        "w": opt.TRAINING.PS_W,   # 256
    }
    val_dataset = get_test_data(val_dir, opt.TESTING.TARGET, img_options)
    testloader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False, num_workers=8, drop_last=False, pin_memory=True)

    model, testloader = accelerator.prepare(model, testloader)

    model.eval()

    with torch.no_grad():
        stat_ssim = 0
        stat_psnr = 0
        size = len(testloader)
        for _, test_data in enumerate(tqdm(testloader)):
            # get the inputs; data is a list of [targets, inputs, filename]
            inp = test_data[0]
            tar = test_data[1]
            filename = test_data[2][0]

            res = model(inp)
            save_image(res, os.path.join(opt.MODEL.MODEL_NAME, session_name, filename))

            stat_psnr += peak_signal_noise_ratio(res, tar, data_range=1)
            stat_ssim += structural_similarity_index_measure(res, tar, data_range=1)

        stat_ssim /= size
        stat_psnr /= size

    print("PSNR: {}, SSIM: {}".format(stat_psnr, stat_ssim))


if __name__ == '__main__':
    test()
