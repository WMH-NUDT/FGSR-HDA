# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
import torch

def make_loss(cfg, num_classes, loss_focal):    # modified by gu

    triplet = TripletLoss()
    print("using soft triplet loss for training")

    def loss_func(score, feat, target, target_cam):

        # ID_LOSS = F.cross_entropy(score, target)
        ID_LOSS = loss_focal(score, target)

        TRI_LOSS = triplet(feat, target)[0]

        return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + \
                   cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
    return loss_func


def make_loss_student(cfg, num_classes, loss_focal):  # modified by gu

    triplet = TripletLoss()
    print("using soft triplet loss for training")

    def loss_func(score_t, score_s, feat, vit_global_feat_t, vit_global_feat_s, resnet_global_feat_t, resnet_global_feat_s, target, target_t, target_s, target_cam):
        # ID_LOSS = F.cross_entropy(score, target)
        eps = 1e-6
        temperature = 2
        ID_LOSS_s = loss_focal(score_s, target_s)
        # ID_LOSS_t = loss_focal(score_t, target_t)

        result_s = torch.argmax(score_s, dim=1)
        result_t = torch.argmax(score_t, dim=1)
        stu_equal_mask = result_s.ne(target_s).int()
        tea_equal_mask = result_t.eq(target_t).int()
        gama = F.relu(F.cross_entropy(score_s, target_s,reduction='none')-F.cross_entropy(score_t, target_t,reduction='none'))
        mask = stu_equal_mask * tea_equal_mask *gama
        soft_stu = F.softmax(resnet_global_feat_s / temperature, dim=1)
        soft_tea = F.softmax(resnet_global_feat_t / temperature, dim=1)
        kd_loss = torch.sum(soft_tea * torch.log(soft_tea / soft_stu + eps), dim=1)
        if torch.sum(mask) != 0:
            KD_LOSS = torch.sum(kd_loss * mask) / torch.sum(mask)
        else:
            KD_LOSS = 0
        for i in range(tea_equal_mask.shape[0]):
            if tea_equal_mask[i]*stu_equal_mask[i] != 1:
                vit_global_feat_t = torch.cat([vit_global_feat_t[:i], vit_global_feat_t[i + 1:]], dim=0)
                target_t = torch.cat([target_t[:i], target_t[i + 1:]], dim=0)
        feat = torch.cat([vit_global_feat_s, vit_global_feat_t], dim=0)
        target = torch.cat([target_s, target_t], dim=0)
        TRI_LOSS = triplet(feat, target)[0]

        return cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS_s + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS + cfg.MODEL.KD_LOSS_WEIGHT * KD_LOSS

    return loss_func


