import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from tqdm import tqdm

from config import Config
from data import get_training_data, get_test_data
from models.model import RGANet
from utils import seed_everything, save_checkpoint, load_checkpoint


def setup(rank, world_size):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # 初始化进程组
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    """清理分布式训练环境"""
    dist.destroy_process_group()


def train_worker(rank, world_size, config_path):
    """每个进程的训练函数"""
    # 在子进程中重新创建 Config 对象（避免序列化问题）
    opt = Config(config_path)
    
    # 设置分布式环境
    setup(rank, world_size)
    
    # 设置随机种子
    seed_everything(opt.OPTIM.SEED + rank)
    
    # 只在主进程创建保存目录
    if rank == 0:
        os.makedirs(opt.TRAINING.SAVE_DIR, exist_ok=True)
    
    loss_mse = nn.MSELoss()
    
    # Data Loader
    train_dir = os.path.join('../dataset', opt.MODEL.SESSION, 'train')
    val_dir = os.path.join('../dataset', opt.MODEL.SESSION, 'test')
    
    train_dataset = get_training_data(train_dir, opt.MODEL.TARGET, img_options={'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})
    val_dataset = get_test_data(val_dir, opt.MODEL.TARGET, img_options={'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})
    
    # 使用 DistributedSampler
    train_sampler = DistributedSampler(
        train_dataset, 
        num_replicas=world_size, 
        rank=rank, 
        shuffle=True
    )
    
    trainloader = DataLoader(
        dataset=train_dataset, 
        batch_size=opt.OPTIM.BATCH_SIZE, 
        shuffle=False,  # 使用 DistributedSampler 时 shuffle 必须为 False
        sampler=train_sampler,
        num_workers=8, 
        drop_last=False, 
        pin_memory=True
    )
    
    testloader = DataLoader(
        dataset=val_dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=4, 
        drop_last=False, 
        pin_memory=True
    )
    
    # Model
    model = RGANet().to(rank)
    
    # 加载预训练权重（如果指定）
    pretrained_weight = getattr(opt.TRAINING, "PRETRAINED_WEIGHT", None)
    if pretrained_weight and pretrained_weight != 'None' and pretrained_weight.strip():
        if os.path.exists(pretrained_weight):
            if rank == 0:
                print(f"加载预训练权重: {pretrained_weight}")
            checkpoint = torch.load(pretrained_weight, map_location=f'cuda:{rank}')
            new_state_dict = {}
            for key, value in checkpoint['state_dict'].items():
                # 移除可能的 'module.' 前缀（处理 DDP 保存的权重）
                if key.startswith('module.'):
                    name = key[7:]
                else:
                    name = key
                new_state_dict[name] = value
            model.load_state_dict(new_state_dict, strict=False)
            if rank == 0:
                print("预训练权重加载完成！")
        else:
            if rank == 0:
                print(f"警告: 预训练权重文件不存在: {pretrained_weight}，将从头开始训练")
    
    # 使用 DDP 包装模型
    # 设置 find_unused_parameters=True 以处理未使用的参数
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=opt.OPTIM.LR_INITIAL,
        betas=(0.9, 0.999), 
        eps=1e-8
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        opt.OPTIM.NUM_EPOCHS, 
        eta_min=opt.OPTIM.LR_MIN
    )
    
    start_epoch = 1
    best_psnr = 0
    best_epoch = 0
    
    # training
    for epoch in range(start_epoch, opt.OPTIM.NUM_EPOCHS + 1):
        # 设置 epoch 以确保每个 epoch 的数据顺序不同
        train_sampler.set_epoch(epoch)
        model.train()
        
        if rank == 0:
            pbar = tqdm(trainloader, desc=f'Epoch {epoch}/{opt.OPTIM.NUM_EPOCHS}')
        else:
            pbar = trainloader
        
        for _, data in enumerate(pbar):
            inp = data[0].contiguous().to(rank)
            tar = data[1].to(rank)
            
            # forward
            optimizer.zero_grad()
            res = model(inp).clamp(0, 1)
            
            train_loss = loss_mse(res, tar) + 0.2 * (1 - structural_similarity_index_measure(res, tar, data_range=1))
            
            # backward
            train_loss.backward()
            optimizer.step()
        
        scheduler.step()
        
        # 同步所有进程
        dist.barrier()
        
        # testing - 只在主进程进行验证
        if epoch % opt.TRAINING.VAL_AFTER_EVERY == 0 and rank == 0:
            model.eval()
            with torch.no_grad():
                psnr = 0
                ssim = 0
                count = 0
                
                val_pbar = tqdm(testloader, desc='Validation')
                for _, test_data in enumerate(val_pbar):
                    inp = test_data[0].contiguous().to(rank)
                    tar = test_data[1].to(rank)
                    
                    res = model(inp).clamp(0, 1)
                    
                    psnr += peak_signal_noise_ratio(res, tar, data_range=1)
                    ssim += structural_similarity_index_measure(res, tar, data_range=1)
                    count += 1
                
                psnr = psnr / count
                ssim = ssim / count
                
                if psnr > best_psnr:
                    # save model - 保存时移除 DDP 的 module. 前缀
                    best_psnr = psnr
                    best_epoch = epoch
                    model_state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                    save_checkpoint({
                        'epoch': epoch,
                        'state_dict': model_state_dict,
                        'optimizer': optimizer.state_dict(),
                    }, epoch, opt.TRAINING.SAVE_DIR, opt.MODEL.MODEL_NAME, opt.MODEL.SESSION)
                
                print("epoch: {}, PSNR: {:.4f}, SSIM: {:.4f}, best PSNR: {:.4f}, best epoch: {}".format(
                    epoch, psnr, ssim, best_psnr, best_epoch))
    
    cleanup()


def main():
    # 使用 2 个 GPU
    world_size = 2
    config_path = 'config.yml'
    
    # 使用多进程启动分布式训练
    # 传递配置文件路径而不是 Config 对象，避免序列化问题
    mp.spawn(train_worker, args=(world_size, config_path), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()