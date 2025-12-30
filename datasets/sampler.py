from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np


class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list)
        for index, (_, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

class RandomIdentitySampler2(Sampler):
    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_instances_per_cam = num_instances // 2
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(lambda: defaultdict(list))
        for index, (_, pid, camid, _) in enumerate(self.data_source):
            self.index_dic[pid][camid].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            cam0_idx = self.index_dic[pid].get(0, [])
            cam1_idx = self.index_dic[pid].get(1, [])
            num0 = len(cam0_idx)
            num1 = len(cam1_idx)
            if num0 < (self.num_instances // 2):
                num0 = self.num_instances // 2
            if num1 < (self.num_instances // 2):
                num1 = self.num_instances // 2
            self.length += num0 + num1 - num0 % (self.num_instances // 2) - num1 % (self.num_instances // 2)

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            # Get indices for cam0 and cam1
            cam0_idxs = copy.deepcopy(self.index_dic[pid].get(0, []))
            cam1_idxs = copy.deepcopy(self.index_dic[pid].get(1, []))
            if len(cam0_idxs) < (self.num_instances // 2):
                cam0_idxs = np.random.choice(cam0_idxs, size=self.num_instances // 2, replace=True)
                cam0_idxs = list(cam0_idxs)
            if len(cam1_idxs) < (self.num_instances // 2):
                cam1_idxs = np.random.choice(cam1_idxs, size=self.num_instances // 2, replace=True)
                cam1_idxs = list(cam1_idxs)
            random.shuffle(cam0_idxs)
            random.shuffle(cam1_idxs)
            batch_idxs = []
            for idx in cam0_idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances // 2:
                    for idx2 in range(self.num_instances // 2):
                        if len(cam1_idxs) == 0:
                            break
                        batch_idxs.append(cam1_idxs[0])
                        cam1_idxs.remove(cam1_idxs[0])
                        if len(batch_idxs) == self.num_instances:
                            batch_idxs_dict[pid].append(batch_idxs)
                            batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length