from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from loss import make_loss_student
from processor import do_train
import random
import torch
import numpy as np
import os
import argparse
from config import cfg
import torch.nn as nn
import torch.nn.functional as F

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

class FocalLoss(nn.Module):
    def __init__(self, class_weights=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_term = (1 - pt) ** self.gamma
        if self.class_weights is not None:
            weights = self.class_weights[targets]
            focal_loss = weights * focal_term * ce_loss
        else:
            focal_loss = focal_term * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="FGSR_HDA Training")
    parser.add_argument(
        "--config_file", default='configs/FGSR_HDA.yml', help="path to config file", type=str
    )
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.freeze()
    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    train_loader, val_loader, num_query, num_classes, camera_num, targets, train_loader_t, cam_num_t, targets_t, val_loader_t,_ = make_dataloader(cfg)

    model_t = make_model(cfg, num_class=num_classes, camera_num=camera_num)
    model_s = make_model(cfg, num_class=num_classes, camera_num=camera_num)
    model_t.load_param_pretrain(cfg.MODEL.TRAIN_PATH)
    class_counts = np.bincount(targets)
    Nmax = class_counts.max()
    Nmin = class_counts.min()
    a = 2  # 根据需求调整
    b = 0.5  # 根据需求调整
    if Nmax == Nmin:
        class_weights = np.ones(len(class_counts), dtype=np.float32)
    else:
        class_weights = a * (Nmax - class_counts) / (Nmax - Nmin) + b
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to("cuda")
    gamma = 2  # 根据需求调整
    loss_focal = FocalLoss(class_weights=class_weights_tensor, gamma=gamma, reduction='mean')

    loss_func = make_loss_student(cfg, num_classes=num_classes, loss_focal=loss_focal)

    optimizer = make_optimizer(cfg, model_s)

    scheduler = create_scheduler(cfg, optimizer)

    do_train(
        cfg,
        model_t,
        model_s,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        loss_func,
        num_query, local_rank = 0
    )

