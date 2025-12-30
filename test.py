import os
from config import cfg
import argparse
from datasets import make_dataloader
from model import make_model
from processor import do_inference
from utils.logger import setup_logger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FGSR_HDA Testing")
    parser.add_argument(
        "--config_file", default="configs/FGSR_HDA.yml", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()



    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    train_loader, val_loader, num_query, num_classes, camera_num, targets, train_loader_t, cam_num_t, targets_t, val_loader_t,pid2label = make_dataloader(cfg)
    model_t = make_model(cfg, num_class=num_classes, camera_num=camera_num)
    model_s = make_model(cfg, num_class=num_classes, camera_num=camera_num)
    model_t.load_param_pretrain(cfg.MODEL.TRAIN_PATH)
    model_s.load_param_pretrain(cfg.TEST.WEIGHT)
    do_inference(cfg,
             model_t,
             model_s,
             val_loader,
             num_query,
             pid2label
             )

