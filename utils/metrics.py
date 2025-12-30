import torch
import numpy as np
import os
from utils.reranking import re_ranking
import pandas as pd
import re
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows
import shutil
def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
               torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_mat.addmm_(1, -2, qf, gf.t())
    return dist_mat.cpu().numpy()

def compute_tp_k(scores, target, k=1):
    assert scores.shape[0] == target.shape[0]
    _, topk_pred = torch.topk(scores, k, dim=1)
    pids_exp=target.unsqueeze(1).expand_as(topk_pred)
    correct = torch.any(topk_pred == pids_exp, dim=1)
    tp_k = torch.sum(correct).item() / target.shape[0]
    return tp_k
def cosine_similarity(qf, gf):
    epsilon = 0.00001
    dist_mat = qf.mm(gf.t())
    qf_norm = torch.norm(qf, p=2, dim=1, keepdim=True)  # mx1
    gf_norm = torch.norm(gf, p=2, dim=1, keepdim=True)  # nx1
    qg_normdot = qf_norm.mm(gf_norm.t())

    dist_mat = dist_mat.mul(1 / qg_normdot).cpu().numpy()
    dist_mat = np.clip(dist_mat, -1 + epsilon, 1 - epsilon)
    dist_mat = np.arccos(dist_mat)
    return dist_mat


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Evaluation with market1501 metric
        Key: for each query identity, its gallery images from the same camera view are discarded.
        """
    num_q, num_g = distmat.shape
    # distmat g
    #    q    1 3 2 4
    #         4 1 2 3
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    indices = np.argsort(distmat, axis=1)
    #  0 2 1 3
    #  1 2 3 0
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    # compute cmc curve for each query
    all_cmc = []
    all_AP = []
    num_valid_q = 0.  # number of valid query
    for q_idx in range(num_q):
        # get query pid and camid
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        # remove gallery samples that have the same pid and camid with query
        order = indices[q_idx]  # select one row
        # remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        # keep = np.invert(remove)
        keep = np.ones_like(g_pids, dtype=bool)

        # compute cmc curve
        # binary vector, positions with value 1 are correct matches
        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1

        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.

        # compute average precision
        # reference: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Average_precision
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        #tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
        tmp_cmc = tmp_cmc / y
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return all_cmc, mAP


class R1_mAP_eval():
    def __init__(self, num_query, max_rank=50, feat_norm=True, reranking=False):
        super(R1_mAP_eval, self).__init__()
        self.num_query = num_query  # 查询集样本数量
        self.max_rank = max_rank  # 计算CMC指标时的最大排名（通常50）
        self.feat_norm = feat_norm  # 是否对特征进行L2归一化
        self.reranking = reranking  # 是否使用重新排序技术

    def reset(self):
        self.score = []
        self.feats = []  # 存储所有特征向量
        self.pids = []  # 存储所有舰船ID
        self.camids = []  # 存储所有摄像头ID
        self.img_path = []
    def update(self, output):  # called once for each batch
        score, feat, pid, camid, img_path = output
        self.score.append(score.cpu())
        self.feats.append(feat.cpu())
        self.pids.extend(np.asarray(pid))
        self.camids.extend(np.asarray(camid))
        self.img_path.extend(np.asarray(img_path))

    def compute_train(self):  # called after each epoch
        scores = torch.cat(self.score, dim=0)
        unique_pids = np.unique(self.pids)
        pids = torch.tensor(np.asarray(self.pids))

        tp_1 = compute_tp_k(scores, pids, k=1)
        tp_2 = compute_tp_k(scores, pids, k=2)
        tp_3 = compute_tp_k(scores, pids, k=3)
        print(f"TP@1:{tp_1}")
        print(f"TP@2:{tp_2}")
        print(f"TP@3:{tp_3}")
        pred_pids = torch.max(scores, dim=1)[1]

        pid_to_name = {
            "1": "US-Burke",
            "2": "US-Zumwalt",
            "3": "US-Wasp",
            "4": "US-Tarawa",
            "5": "US-Whidbey",
            "6": "US-Austin",
            "7": "US-SanAnton",
            "8": "US-Puller",
            "9": "US-JohnLewis",
            "10": "US-Ford",
            "11": "US-HenryKaiser",
            "12": "US-LewisClark",
            "13": "US-Supplyfast",
            "14": "US-Mercy",
            "15": "US-BluRidge",
            "16": "JPN-Lzumo",
            "17": "JPN-Hyuga",
            "18": "US-Enterprise",
            "19": "JPN-Osumi",
            "20": "JPN-L",
            "21": "JPN-M",
            "22": "JPN-S",
            "23": "JPN-Abukuma",
            "24": "JPN-Towada",
            "25": "JPN-Uraga",
            "26": "JPN-Chiyoga",
            "27": "JPN-Kashima",
            "28": "US-Hawk",
            "29": "JPN-Masyuu",
            "30": "JPN-Tenryu",
            '31': "US-Iowa",
            "32": "US-Nimitz",
            "33": "US-Midway",
            "34": "US-Independence",
            "35": "US-Perry",
            "36": "US-Freedom",
            "37": "US-Ticonderoga",
        }
        # for idx in range(int(pred_pids.shape[0])):
        #     if pred_pids[idx] != pids[idx]:
        #         print(f"ERROR SHIP:{self.img_path[idx]},confuse{pid_to_name.get(f'{pids[idx]}')} to {pid_to_name.get(f'{pred_pids[idx]}')}")

        # 初始化混淆矩阵
        num_classes = len(unique_pids)
        confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)

        # 填充混淆矩阵
        pid_to_idx = {}
        for idx, pid in enumerate(unique_pids):
            # 将ID格式化为4位字符串
            pid_to_idx[pid] = idx

        # 填充混淆矩阵
        for true_pid, pred_pid in zip(pids.numpy(), pred_pids.numpy()):
            true_idx = pid_to_idx[true_pid]
            pred_idx = pid_to_idx[pred_pid]
            confusion_matrix[true_idx][pred_idx] += 1
        # 准备类别名称列表
        class_names = []
        for pid in unique_pids:
            # 格式化ID为4位字符串
            formatted_pid = f"{pid}"
            # 获取名称，如果找不到则使用ID
            class_name = pid_to_name.get(formatted_pid, f"Unknown_{formatted_pid}")
            class_names.append(class_name)

        # 计算最大名称长度用于对齐
        max_name_len = max(len(name) for name in class_names)
        max_count_width = len(str(np.max(confusion_matrix)))
        cell_width = max(4, max_count_width)
        # 创建美化后的混淆矩阵字符串
        # 表头（列名称）
        header = " " * (max_name_len + 2)  # 左上角空白
        for name in class_names:
            # 截断名称以适应显示（保留前10个字符）
            truncated_name = name[:10] if len(name) > 10 else name
            header += f"{truncated_name:^{cell_width + 2}}"  # 使用计算出的单元格宽度
        header += "\n"

        # 表格内容
        matrix_str = ""
        for i, true_name in enumerate(class_names):
            # 行名称（真实类别）
            truncated_true_name = true_name[:max_name_len]  # 确保不超过最大长度
            matrix_str += f"{truncated_true_name:<{max_name_len}} | "

            # 添加混淆矩阵值
            for j in range(len(class_names)):
                count = confusion_matrix[i][j]
                # 高亮显示对角线（正确分类）
                highlight = "\033[92m" if i == j else ""  # 绿色高亮
                reset = "\033[0m" if i == j else ""

                matrix_str += f"{highlight}{count:>{cell_width}}{reset} "  # 右对齐计数值

            matrix_str += "\n"

        # 添加分隔线
        separator = "-" * (max_name_len + 2) + "+"
        for _ in range(len(class_names)):
            separator += "-" * (cell_width + 2)  # 每个单元格的宽度+2（空格）
        separator += "\n"
        # 组合所有部分
        pretty_confusion_matrix = header + separator + matrix_str
        return self.pids, self.camids, pretty_confusion_matrix, unique_pids, pred_pids

    def compute_test(self, label2pid):  # called after each epoch
        scores = torch.cat(self.score, dim=0)
        unique_pids = np.unique(self.pids)
        pids = torch.tensor(np.asarray(self.pids))

        tp_1 = compute_tp_k(scores, pids, k=1)
        tp_2 = compute_tp_k(scores, pids, k=2)
        tp_3 = compute_tp_k(scores, pids, k=3)
        print(f"TP@1:{tp_1}")
        print(f"TP@2:{tp_2}")
        print(f"TP@3:{tp_3}")
        pred_pids = torch.max(scores, dim=1)[1]

        pid_to_name = {
            "1": "US-Burke",
            "2": "US-Zumwalt",
            "3": "US-Wasp",
            "4": "US-Tarawa",
            "5": "US-Whidbey",
            "6": "US-Austin",
            "7": "US-SanAnton",
            "8": "US-Puller",
            "9": "US-JohnLewis",
            "10": "US-Ford",
            "11": "US-HenryKaiser",
            "12": "US-LewisClark",
            "13": "US-Supplyfast",
            "14": "US-Mercy",
            "15": "US-BluRidge",
            "16": "JPN-Lzumo",
            "17": "JPN-Hyuga",
            "18": "US-Enterprise",
            "19": "JPN-Osumi",
            "20": "JPN-L",
            "21": "JPN-M",
            "22": "JPN-S",
            "23": "JPN-Abukuma",
            "24": "JPN-Towada",
            "25": "JPN-Uraga",
            "26": "JPN-Chiyoga",
            "27": "JPN-Kashima",
            "28": "US-Hawk",
            "29": "JPN-Masyuu",
            "30": "JPN-Tenryu",
            '31': "US-Iowa",
            "32": "US-Nimitz",
            "33": "US-Midway",
            "34": "US-Independence",
            "35": "US-Perry",
            "36": "US-Freedom",
            "37": "US-Ticonderoga",
        }
        # 初始化混淆矩阵
        num_classes = len(unique_pids)
        confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)

        # 填充混淆矩阵
        pid_to_idx = {}
        for idx, pid in enumerate(unique_pids):
            # 将ID格式化为4位字符串
            pid_to_idx[pid] = idx

        # 填充混淆矩阵
        for true_pid, pred_pid in zip(pids.numpy(), pred_pids.numpy()):
            true_idx = pid_to_idx[true_pid]
            pred_idx = pid_to_idx[pred_pid]
            confusion_matrix[true_idx][pred_idx] += 1
        # 准备类别名称列表
        class_names = []
        for pid in unique_pids:
            # 格式化ID为4位字符串
            formatted_pid = f"{label2pid[pid]}"
            # 获取名称，如果找不到则使用ID
            class_name = pid_to_name.get(formatted_pid, f"Unknown_{formatted_pid}")
            class_names.append(class_name)

        # 计算最大名称长度用于对齐
        max_name_len = max(len(name) for name in class_names)
        max_count_width = len(str(np.max(confusion_matrix)))
        cell_width = max(4, max_count_width)
        # 创建美化后的混淆矩阵字符串
        # 表头（列名称）
        header = " " * (max_name_len + 2)  # 左上角空白
        for name in class_names:
            # 截断名称以适应显示（保留前10个字符）
            truncated_name = name[:10] if len(name) > 10 else name
            header += f"{truncated_name:^{cell_width + 2}}"  # 使用计算出的单元格宽度
        header += "\n"

        # 表格内容
        matrix_str = ""
        for i, true_name in enumerate(class_names):
            # 行名称（真实类别）
            truncated_true_name = true_name[:max_name_len]  # 确保不超过最大长度
            matrix_str += f"{truncated_true_name:<{max_name_len}} | "

            # 添加混淆矩阵值
            for j in range(len(class_names)):
                count = confusion_matrix[i][j]
                # 高亮显示对角线（正确分类）
                highlight = "\033[92m" if i == j else ""  # 绿色高亮
                reset = "\033[0m" if i == j else ""

                matrix_str += f"{highlight}{count:>{cell_width}}{reset} "  # 右对齐计数值

            matrix_str += "\n"

        # 添加分隔线
        separator = "-" * (max_name_len + 2) + "+"
        for _ in range(len(class_names)):
            separator += "-" * (cell_width + 2)  # 每个单元格的宽度+2（空格）
        separator += "\n"
        # 组合所有部分
        pretty_confusion_matrix = header + separator + matrix_str

        return self.pids, self.camids, pretty_confusion_matrix, unique_pids, pred_pids
