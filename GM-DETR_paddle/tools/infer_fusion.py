# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import sys
import glob
import ast

from typing import List

# add python path of PaddleDetection to sys.path
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

import warnings
warnings.filterwarnings('ignore')

from PIL import Image, ImageOps, ImageDraw

import paddle
import numpy as np

from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer, Trainer_ARSL
from ppdet.metrics import get_infer_results
from ppdet.utils.check import (check_config, check_gpu, check_mlu, check_npu,
                               check_version, check_xpu)
from ppdet.utils.cli import ArgsParser, merge_args
from ppdet.slim import build_slim_model
from ppdet.utils.logger import setup_logger
from ppdet.data.transform.operators import _resolve_modal_pair, _resolve_rgb_fallbacks
from ppdet.data.source.category import get_categories

logger = setup_logger('dual_modal_infer')


def parse_args():
    parser = ArgsParser()
    parser.add_argument(
        "--infer_dir",
        type=str,
        default=None,
        help="Directory that stores thermal images for inference.")
    parser.add_argument(
        "--infer_img",
        type=str,
        default=None,
        help="Single thermal image path, overrides --infer_dir when set.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory where fused visualizations are saved.")
    parser.add_argument(
        "--draw_threshold",
        type=float,
        default=0.5,
        help="Score threshold used when drawing detections.")
    parser.add_argument(
        "--slim_config",
        default=None,
        type=str,
        help="Configuration file of slim method.")
    parser.add_argument(
        "--use_vdl",
        type=bool,
        default=False,
        help="Whether to record data to VisualDL (unused here).")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on: 'cpu' or 'gpu'. If not set, uses config/device detection.")
    parser.add_argument(
        "--debug",
        action='store_true',
        help="Enable debug logging and per-step timestamps.")
    parser.add_argument(
        "--max_images",
        type=int,
        default=10,
        help="Number of paired samples to visualize; set <=0 to disable limit.")
    parser.add_argument(
        "--fusion_alpha",
        type=float,
        default=0.5,
        help="Weight for blending IR (0) and RGB (1) images when creating fused views.")
    parser.add_argument(
        "--save_suffix",
        type=str,
        default="fusion",
        help="Suffix appended to fused visualization filenames.")
    args = parser.parse_args()
    return args


def get_test_images(infer_dir: str, infer_img: str) -> List[str]:
    """Collect all inference image paths from the given directory or file."""
    assert infer_img is not None or infer_dir is not None, \
        "--infer_img or --infer_dir should be set"
    assert infer_img is None or os.path.isfile(infer_img), \
        f"{infer_img} is not a file"
    assert infer_dir is None or os.path.isdir(infer_dir), \
        f"{infer_dir} is not a directory"

    if infer_img and os.path.isfile(infer_img):
        return [infer_img]

    infer_dir = os.path.abspath(infer_dir)
    exts = ['jpg', 'jpeg', 'png', 'bmp']
    exts.extend(ext.upper() for ext in exts)

    images = set()
    for ext in exts:
        images.update(glob.glob(os.path.join(infer_dir, f'*.{ext}')))

    images = sorted(list(images))
    assert images, f"No image found in {infer_dir}"
    logger.info("Found %d inference images in total.", len(images))
    return images


def prepare_trainer(cfg):
    ssod_method = cfg.get('ssod_method', None)
    logger.info("Preparing trainer and loading weights: %s", cfg.weights)
    if ssod_method == 'ARSL':
        trainer = Trainer_ARSL(cfg, mode='test')
        trainer.load_weights(cfg.weights, ARSL_eval=True)
    else:
        trainer = Trainer(cfg, mode='test')
        trainer.load_weights(cfg.weights)
    return trainer


def fuse_modalities(thermal_path: str, visible_path: str, alpha: float) -> Image.Image:
    """Create a blended RGB image from thermal and visible inputs."""
    alpha = max(0.0, min(1.0, alpha))
    thermal = Image.open(thermal_path).convert('RGB')
    visible = Image.open(visible_path).convert('RGB')
    thermal = ImageOps.exif_transpose(thermal)
    visible = ImageOps.exif_transpose(visible)
    # Image.blend: output = (1 - alpha) * thermal + alpha * visible
    fused = Image.blend(thermal, visible, alpha)
    return fused


def draw_bbox_simple(image: Image.Image,
                     catid2name,
                     detections,
                     threshold: float) -> Image.Image:
    """Overlay axis-aligned boxes without triggering font downloads."""
    draw = ImageDraw.Draw(image)
    palette = ['red', 'lime', 'cyan', 'yellow', 'magenta', 'orange']
    for idx, det in enumerate(detections or []):
        score = det.get('score', 0.0)
        if score < threshold:
            continue
        cat_id = det.get('category_id')
        bbox = det.get('bbox', [])
        if len(bbox) != 4:
            continue
        xmin, ymin, w, h = bbox
        xmax = xmin + w
        ymax = ymin + h
        color = palette[idx % len(palette)]
        draw.rectangle([(xmin, ymin), (xmax, ymax)], outline=color, width=2)
        label = f"{catid2name.get(cat_id, cat_id)} {score:.2f}"
        text_y = ymin - 12 if ymin - 12 > 0 else ymin + 5
        draw.text((xmin, text_y), label, fill=color)
    return image


def build_save_path(output_dir: str, image_path: str, suffix: str) -> str:
    base = os.path.basename(image_path)
    stem, ext = os.path.splitext(base)
    tagged = f"{stem}_{suffix}{ext}"
    return os.path.join(output_dir, tagged)


def predict_and_visualize(trainer,
                          cfg,
                          images: List[str],
                          output_dir: str,
                          draw_threshold: float,
                          alpha: float,
                          suffix: str):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    logger.info('Starting trainer.predict for %d images', len(images))
    results = trainer.predict(
        images,
        draw_threshold=draw_threshold,
        output_dir=output_dir,
        save_results=False,
        visualize=False)
    logger.info('trainer.predict returned %d batches of results', len(results))

    imid2path = trainer.dataset.get_imid2path()
    anno_file = trainer.dataset.get_anno()
    clsid2catid, catid2name = get_categories(cfg.metric, anno_file=anno_file)

    processed = 0
    total_target = len(images)

    for outs in results:
        batch_res = get_infer_results(outs, clsid2catid)
        bbox_num = outs['bbox_num'] if 'bbox_num' in outs else np.zeros(1)
        bbox_num = np.asarray(bbox_num).astype('int32')
        start = 0
        for i, im_id in enumerate(outs['im_id']):
            end = start + bbox_num[i]
            bbox_res = batch_res['bbox'][start:end] if 'bbox' in batch_res else None
            thermal_path = imid2path[int(im_id)]
            _, rgb_path = _resolve_modal_pair(thermal_path)
            rgb_path = _resolve_rgb_fallbacks(rgb_path)
            if not os.path.exists(rgb_path):
                rgb_path = thermal_path
            fused = fuse_modalities(thermal_path, rgb_path, alpha)
            if bbox_res is not None and len(bbox_res) > 0:
                fused = draw_bbox_simple(fused, catid2name, bbox_res, draw_threshold)
            save_path = build_save_path(output_dir, thermal_path, suffix)
            fused.save(save_path, quality=95)
            logger.info("Saved fused visualization: %s", save_path)
            processed += 1
            start = end
            if processed >= total_target:
                logger.info('Reached target count %d, stopping visualization loop', total_target)
                return


def run(args, cfg):
    if args.device:
        if args.device.lower() == 'cpu':
            paddle.set_device('cpu')
            logger.info('Forcing device: CPU')
        elif args.device.lower() == 'gpu':
            paddle.set_device('gpu')
            logger.info('Forcing device: GPU')
        else:
            logger.warning('Unknown device %s, falling back to config detection', args.device)

    trainer = prepare_trainer(cfg)
    images = get_test_images(args.infer_dir, args.infer_img)
    if args.max_images and args.max_images > 0:
        images = images[:args.max_images]
        logger.info("Processing the first %d images.", len(images))
    else:
        logger.info("Processing all %d images.", len(images))

    if args.debug:
        import time
        t0 = time.time()
        logger.info('Debug mode ON: start predict_and_visualize at %s', t0)

    try:
        predict_and_visualize(
            trainer,
            cfg,
            images,
            args.output_dir,
            args.draw_threshold,
            args.fusion_alpha,
            args.save_suffix)
    except Exception as e:
        logger.exception('Inference failed with exception: %s', e)
        raise
    finally:
        if args.debug:
            import time
            logger.info('Debug mode: finished, elapsed %.3f sec', time.time() - t0)


def main():
    FLAGS = parse_args()
    cfg = load_config(FLAGS.config)
    merge_args(cfg, FLAGS)
    merge_config(FLAGS.opt)

    if 'use_npu' not in cfg:
        cfg.use_npu = False
    if 'use_xpu' not in cfg:
        cfg.use_xpu = False
    if 'use_gpu' not in cfg:
        cfg.use_gpu = False
    if 'use_mlu' not in cfg:
        cfg.use_mlu = False

    if cfg.use_gpu:
        paddle.set_device('gpu')
    elif cfg.use_npu:
        paddle.set_device('npu')
    elif cfg.use_xpu:
        paddle.set_device('xpu')
    elif cfg.use_mlu:
        paddle.set_device('mlu')
    else:
        paddle.set_device('cpu')

    if FLAGS.slim_config:
        cfg = build_slim_model(cfg, FLAGS.slim_config, mode='test')

    check_config(cfg)
    check_gpu(cfg.use_gpu)
    check_npu(cfg.use_npu)
    check_xpu(cfg.use_xpu)
    check_mlu(cfg.use_mlu)
    check_version()

    run(FLAGS, cfg)


if __name__ == '__main__':
    main()
