import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
from loss import clip_loss
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image
import torchvision.transforms as T
from sklearn.manifold import TSNE
import seaborn as sns

matplotlib.use("Agg")


def do_train_t(cfg,
               model,
               train_loader,
               val_loader,
               optimizer,
               scheduler,
               loss_fn,
               num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None

    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                              find_unused_parameters=True)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()

    # train
    if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
        model.module.train_with_single()
    else:
        model.train_with_single()
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()
        for n_iter, data in enumerate(train_loader):
            img, vid, target_cam, target_view, img_wh = data
            optimizer.zero_grad()
            # optimizer_center.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            target_cam = target_cam.to(device)
            img_wh = img_wh.to(device)
            with amp.autocast(enabled=True):
                cls_score, vit_global_feat, resnet_feat, resnet_global_feat = model(img, target, cam_label=target_cam,
                                                                                    img_wh=img_wh)
                loss = loss_fn(cls_score, vit_global_feat, target, target_cam)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            acc = (cls_score.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            torch.save(model.state_dict(),
                       os.path.join(cfg.OUTPUT_DIR, 'teacher_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            model.eval()
            for n_iter, (img, vid, camid, camids, target_view, img_path, img_wh) in enumerate(val_loader):
                with torch.no_grad():
                    img = img.to(device)
                    camids = camids.to(device)
                    img_wh = img_wh.to(device)
                    cls_score, vit_global_feat, resnet_feat, resnet_global_feat = model(img, cam_label=camids,
                                                                                        img_wh=img_wh)
                    evaluator.update((cls_score, vit_global_feat, vid, camid, img_path))
            _, _, confusion_matrix, unique_pids, _ = evaluator.compute_train()
            torch.cuda.empty_cache()


def do_train(cfg,
             model_t,
             model_s,
             train_loader,
             val_loader,
             optimizer,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None

    if device:
        model_t.to(local_rank)
        model_s.to(local_rank)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()

    # train
    model_s.train_with_single()
    model_t.eval()
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model_s.train()
        for n_iter, (img, vid, target_cam, target_view, img_wh) in enumerate(train_loader):
            optimizer.zero_grad()
            rgb_id = torch.where(target_cam == 0)[0]  ##根据camera_id分离RGB\SAR数据
            sar_id = torch.where(target_cam == 1)[0]
            img_t = img[rgb_id].to(device)
            target_t = vid[rgb_id].to(device)
            img_s = img[sar_id].to(device)
            target_s = vid[sar_id].to(device)
            target_cam = target_cam.to(device)
            img_wh_t = img_wh[rgb_id].to(device)
            img_wh_s = img_wh[sar_id].to(device)
            with amp.autocast(enabled=True):
                with torch.no_grad():
                    cls_score_t, vit_global_feat_t, resnet_feat_t, resnet_global_feat_t = model_t(img_t, target_t,
                                                                                                  cam_label=target_cam,
                                                                                                  img_wh=img_wh_t)
                cls_score_s, vit_global_feat_s, resnet_feat_s, resnet_global_feat_s = model_s(img_s, target_s,
                                                                                              cam_label=target_cam,
                                                                                              img_wh=img_wh_s)
                vit_global_feat = torch.zeros(img.shape[0], vit_global_feat_s.shape[1], dtype=vit_global_feat_s.dtype,
                                              device=vit_global_feat_s.device)
                vit_global_feat[rgb_id] = vit_global_feat_t
                vit_global_feat[sar_id] = vit_global_feat_s
                target = torch.zeros(img.shape[0], dtype=target_s.dtype, device=target_s.device)
                target[rgb_id] = target_t
                target[sar_id] = target_s
                loss = loss_fn(cls_score_t, cls_score_s, vit_global_feat, vit_global_feat_t, vit_global_feat_s,
                               resnet_global_feat_t, resnet_global_feat_s, target, target_t, target_s, target_cam)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            acc = (cls_score_s.max(1)[1] == target_s).float().mean()

            loss_meter.update(loss.item(), img_s.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            torch.save(model_s.state_dict(),
                       os.path.join(cfg.OUTPUT_DIR, 'student37_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            model_s.eval()
            for n_iter, (img, vid, camid, camids, target_view, img_path, img_wh) in enumerate(val_loader):
                with torch.no_grad():
                    img = img.to(device)
                    camids = camids.to(device)
                    img_wh = img_wh.to(device)
                    cls_score, vit_global_feat, resnet_feat, resnet_global_feat = model_s(img, cam_label=camids,
                                                                                          img_wh=img_wh)
                    evaluator.update((cls_score, vit_global_feat, vid, camid, img_path))
            _, _, confusion_matrix, unique_pids, _ = evaluator.compute_train()
            torch.cuda.empty_cache()


def do_inference(cfg,
                 model_t,
                 model_s,
                 val_loader,
                 num_query,
                 pid2label):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    if device:
        model_t.to(device)
        model_s.to(device)
    evaluator.reset()

    model_t.eval()
    model_s.eval()
    img_path_list = []
    # 创建保存注意力图的目录
    cam_output_dir = os.path.join(cfg.OUTPUT_DIR, "attention_maps")
    os.makedirs(cam_output_dir, exist_ok=True)
    # 创建保存t-SNE可视化的目录
    tsne_output_dir = os.path.join(cfg.OUTPUT_DIR, "tsne_visualization")
    os.makedirs(tsne_output_dir, exist_ok=True)

    # 用于存储特征和标签的列表
    all_features = []
    all_labels = []
    label2pid = {v: k for k,v in pid2label.items()}
    for n_iter, (img, vid, camid, camids, target_view, img_path, img_wh) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            camids = camids.to(device)
            img_wh = img_wh.to(device)
            cls_score, vit_global_feat, resnet_feat, resnet_global_feat = model_s(img, cam_label=camids, img_wh=img_wh)
            evaluator.update((cls_score, vit_global_feat, vid, camid, img_path))

            img_path_list.extend(img_path)

            # 收集特征和标签
            all_features.append(vit_global_feat.cpu().numpy())
            all_labels.extend(np.asarray(vid))
    _, _, confusion_matrix, unique_pids, pred_pids = evaluator.compute_test(label2pid)


