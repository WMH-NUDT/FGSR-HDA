# encoding: utf-8
import glob
import os.path as osp
from .bases import BaseImageDataset


class Ship_Datset(BaseImageDataset):
    dataset_dir = 'MOSAR_Ship'

    def __init__(self, root='', verbose=True, pid_begin = 0, **kwargs):
        super(Ship_Datset, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.train_t_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_t_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        self._check_before_run()
        self.pid_begin = pid_begin
        train, train_pair, targets = self._process_dir_train(self.train_dir, relabel=True)
        train_t, targets_t, _ = self._process_dir_train_t(self.train_t_dir, relabel=True)
        query_t, targets_tq, pid2label = self._process_dir_train_t(self.train_t_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=True)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> Dataset loaded")
            self.print_dataset_statistics(train, query, gallery)
            if train_pair is not None:
                print("Number of RGB-SAR pair: {}".format(len(train_pair)))
                print("  ----------------------------------------")

        self.train = train
        self.train_t = train_t
        self.targets = targets
        self.targets_t = targets_t
        self.train_pair = train_pair
        self.query = query
        self.query_t = query_t
        self.gallery = gallery
        self.pid2label = pid2label

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_train_pair_pids, self.num_train_pair_imgs, self.num_train_pair_cams, self.num_train_pair_vids = self.get_imagedata_info_pair(self.train_pair)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        self.num_train_t_pids, self.num_train_t_imgs, self.num_train_t_cams, self.num_train_t_vids = self.get_imagedata_info(self.train_t)
    def get_imagedata_info_pair(self, data):
        pids, cams, tracks = [], [], []

        for img in data:
            for _, pid, camid, trackid in img:
                pids += [pid]
                cams += [camid]
                tracks += [trackid]
        pids = set(pids)
        cams = set(cams)
        tracks = set(tracks)
        num_pids = len(pids)
        num_cams = len(cams)
        num_imgs = len(data)
        num_views = len(tracks)
        return num_pids, num_imgs, num_cams, num_views

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.tif'))

        pid_container = set()
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            # camid 0 for RGB, 1 for SAR
            camid = 0 if img_path.split('\\')[-1].split('_')[-1] == 'RGB.tif' else 1
            if relabel: pid = pid2label[pid]

            dataset.append((img_path, self.pid_begin + pid, camid, 1))
        return dataset

    def _process_dir_train(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.tif'))

        RGB_paths = [i for i in img_paths if i.endswith('RGB.tif')]
        pid2sar = {}

        pid_container = set()
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            pid_container.add(pid)
            if img_path.endswith('SAR.tif'):
                if pid not in pid2sar:
                    pid2sar[pid] = [img_path]
                else:
                    pid2sar[pid].append(img_path)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        dataset = []
        targets = []
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            # camid 0 for RGB, 1 for SAR
            camid = 0 if img_path.split('\\')[-1].split('_')[-1] == 'RGB.tif' else 1
            if relabel: pid = pid2label[pid]
            dataset.append((img_path, self.pid_begin + pid, camid, 1))
            targets.append(self.pid_begin + pid)
        dataset_pair = []
        for img_path in sorted(RGB_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            if pid not in pid2sar.keys():
                continue
            for sar_path in pid2sar[pid]:
                dataset_pair.append([(img_path, self.pid_begin + pid, 0, 1),
                                     (sar_path, self.pid_begin + pid, 1, 1)])

        return dataset, dataset_pair, targets

    def _process_dir_train_t(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.tif'))

        RGB_paths = [i for i in img_paths if i.endswith('RGB.tif')]
        pid2sar = {}

        pid_container = set()
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            pid_container.add(pid)
            if img_path.endswith('SAR.tif'):
                if pid not in pid2sar:
                    pid2sar[pid] = [img_path]
                else:
                    pid2sar[pid].append(img_path)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        dataset = []
        targets = []
        for img_path in sorted(img_paths):
            pid = int(img_path.split('\\')[-1].split('_')[0])
            # camid 0 for RGB, 1 for SAR
            camid = 0 if img_path.split('\\')[-1].split('_')[-1] == 'RGB.tif' else 1
            if relabel: pid = pid2label[pid]

            if camid == 0:
                dataset.append((img_path, self.pid_begin + pid, camid, 1))
                targets.append(self.pid_begin + pid)
        return dataset, targets, pid2label