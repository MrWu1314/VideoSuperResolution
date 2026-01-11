import argparse
import pprint

import torch

from model import Model
from utils import getLogger

logger = getLogger(__name__)


def main():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # parse the configuarations
    parser = argparse.ArgumentParser(description='Additioal configurations for testing',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--gpu_ids',
                        type=str,
                        default='-1',
                        help='IDs of GPUs to use (please use `,` to split multiple IDs); -1 means CPU only')
    parser.add_argument('--tt_file',
                        type=str,
                        default='../datasets/test/image_SRF_4/img_103_SRF_4_LR.png',
                        help='Path to the list of testing files')
    parser.add_argument('--ckpt_dir',
                        type=str,
                        default='./exp',
                        help='Name of the directory to write log')
    parser.add_argument('--model_file',
                        type=str,
                        default='./exp/models/4x/best.pt',
                        help='Path to the model file')
    parser.add_argument('--est_path',
                        type=str,
                        default='../output/4x/est_img_IN_3.png',
                        help='Path to dump estimates')
    parser.add_argument('--model_version',
                        type=str,
                        default='v1',
                        choices=['v1', 'v2', 'v3'],
                        help='Model version to test: v1 (configurable with IN), v2 (standard SRResNet), v3 (lite model)')

    args = parser.parse_args()
    logger.info('Arguments in command:\n{}'.format(pprint.pformat(vars(args))))

    model = Model(model_version=args.model_version)
    model.test(args)


if __name__ == '__main__':
    main()
