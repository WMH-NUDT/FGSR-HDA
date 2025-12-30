import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler2, RandomIdentitySampler

from .Ship_Datset import Ship_Datset


__factory = {
    'Ship': Ship_Datset,
}


def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _, img_size = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    img_size = torch.tensor(img_size, dtype=torch.float32)
    return torch.stack(imgs, dim=0), pids, camids, viewids, img_size


def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths, img_size = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    img_size = torch.tensor(img_size, dtype=torch.float32)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths, img_size


def make_dataloader(cfg):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)

    train_set = ImageDataset(dataset.train, train_transforms)
    train_set_t = ImageDataset(dataset.train_t, train_transforms)
    targets = dataset.targets
    targets_t = dataset.targets_t
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    cam_num_t = dataset.num_train_cams
    pid2label = dataset.pid2label
    train_loader = DataLoader(
        train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
        sampler=RandomIdentitySampler2(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),##NUM_INSTANCE	每个ID在批次中的图像数，使每个ID的图像有4张
        num_workers=num_workers, collate_fn=train_collate_fn
    )

    train_loader_t = DataLoader(
        train_set_t, batch_size=cfg.SOLVER.IMS_PER_BATCH,
        sampler=RandomIdentitySampler(dataset.train_t, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),##NUM_INSTANCE	每个ID在批次中的图像数，使每个ID的图像有4张
        num_workers=num_workers, collate_fn=train_collate_fn
    )

    val_set = ImageDataset(dataset.query, val_transforms)
    val_set_t = ImageDataset(dataset.query_t, val_transforms)
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    val_loader_t = DataLoader(
        val_set_t, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    if cfg.SOLVER.IMS_PER_BATCH % 2 != 0:
        raise ValueError('cfg.SOLVER.IMS_PER_BATCH should be even number')
    return train_loader, val_loader, len(dataset.query), num_classes, cam_num, targets, train_loader_t, cam_num_t, targets_t, val_loader_t, pid2label

