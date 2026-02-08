import os
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure, multiscale_structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.functional.regression import mean_absolute_error
from PIL import Image
import torchvision.transforms.functional as F
from tqdm import tqdm
import pandas as pd
import torch
import colour
import numpy as np

def compute_deltaE2000_cuda(rgb1, rgb2):
    # Convert RGB tensors to Lab color space
    # First convert to numpy arrays and move to CPU
    rgb1_np = rgb1.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    rgb2_np = rgb2.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    
    # Convert RGB to Lab
    xyz1 = colour.sRGB_to_XYZ(rgb1_np)
    xyz2 = colour.sRGB_to_XYZ(rgb2_np)

    lab1 = colour.XYZ_to_Lab(xyz1)
    lab2 = colour.XYZ_to_Lab(xyz2)
    
    # Compute deltaE2000
    deltaE = colour.delta_E(lab1, lab2, method='CIE 2000')
    
    # Return mean deltaE
    return float(np.mean(deltaE))

criterion_lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda()

tar_folder = 'target'
datasets = os.listdir(tar_folder)
res_folder = 'results'
methods = os.listdir(res_folder)

for ds in datasets:
    lst = pd.DataFrame({})
    for method in methods:
        metric = {'Method': method, 'PSNR': 0, 'SSIM': 0, 'MS-SSIM': 0, 'LPIPS': 0, 'deltaE2000': 0}
        imgs = os.listdir(os.path.join(tar_folder, ds))
        stat_psnr = 0
        stat_ssim = 0
        stat_msssim = 0
        stat_lpips = 0
        stat_deltaE = 0
        
        for img in tqdm(imgs):
            if '.png' in img or '.jpg' in img:
                res = Image.open(os.path.join(res_folder, method, ds, img)).convert('RGB')
                tar = Image.open(os.path.join(tar_folder, ds, img)).convert('RGB')

                res = F.to_tensor(res)
                tar = F.to_tensor(tar)

                tar = F.resize(tar, (256, 256))
                
                if res.shape[1] != tar.shape[1] or res.shape[2] != tar.shape[2]:
                    res = F.resize(res, (256, 256))

                res = res.unsqueeze(0).cuda()
                tar = tar.unsqueeze(0).cuda()

                stat_psnr += peak_signal_noise_ratio(res, tar, data_range=1).item()
                stat_ssim += structural_similarity_index_measure(res, tar, data_range=1).item()
                stat_msssim += multiscale_structural_similarity_index_measure(res, tar, data_range=1).item()
                stat_lpips += criterion_lpips(res, tar).item()
                stat_deltaE += compute_deltaE2000_cuda(res, tar)

        n_imgs = len([img for img in imgs if '.png' in img or '.jpg' in img])
        stat_psnr /= n_imgs
        stat_ssim /= n_imgs
        stat_msssim /= n_imgs
        stat_lpips /= n_imgs
        stat_deltaE /= n_imgs

        metric['PSNR'] = round(stat_psnr, 5)
        metric['SSIM'] = round(stat_ssim, 5)
        metric['MS-SSIM'] = round(stat_msssim, 5)
        metric['LPIPS'] = round(stat_lpips, 5)
        metric['deltaE2000'] = round(stat_deltaE, 5)
        
        df = pd.DataFrame(metric, index=[0])
        lst = pd.concat([lst, df])
    
    lst.to_csv(ds + '.csv', index=False)