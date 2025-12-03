#!/usr/bin/env python3
"""Run inference on a single thermal image and render fused visualization."""

import argparse
import os
import sys
from typing import Tuple

from PIL import Image, ImageOps
import paddle

# add PaddleDetection path
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer
from ppdet.utils.cli import merge_args
from ppdet.utils.logger import setup_logger
from ppdet.data.transform.operators import _resolve_modal_pair, _resolve_rgb_fallbacks
from tools.trainer_helper import build_trainer_for_infer  # placeholder

logger = setup_logger('run_single_fusion')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Config file path.')
    parser.add_argument('--weights', required=True, help='Model weights path.')
    parser.add_argument('--thermal_image', required=True, help='Thermal image path.')
    parser.add_argument('--output', required=True, help='Output fused image path.')
    parser.add_argument('--draw_threshold', type=float, default=0.5)
    parser.add_argument('--fusion_alpha', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='gpu')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()


def load_model(cfg_path: str, weights: str, device: str) -> Trainer:
    cfg = load_config(cfg_path)
    merge_config([])
    cfg.weights = weights
    if device == 'cpu':
        paddle.set_device('cpu')
    else:
        paddle.set_device('gpu')
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(cfg.weights)
    return trainer


def main():
    args = parse_args()


if __name__ == '__main__':
    main()
