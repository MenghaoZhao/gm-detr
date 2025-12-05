""""by lyuwenyu
"""


import torch 
import torch.nn as nn 
import math
import random

import torchvision
torchvision.disable_beta_transforms_warning()
from torchvision import datapoints

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from torchvision.transforms.v2.utils import is_simple_tensor, query_chw
from torchvision.transforms.v2._color import ColorJitter

import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

from PIL import Image 
from typing import Any, Dict, List, Optional

from src.core import register, GLOBAL_CONFIG

from torchvision.transforms.v2._transform import _RandomApplyTransform
from torchvision import datapoints, transforms as _transforms

from typing import Any, Callable, cast, Dict, List, Mapping, Optional, Sequence, Type, Union
import collections
from contextlib import suppress

__all__ = ['Compose', ]


RandomPhotometricDistort = register(T.RandomPhotometricDistort)
RandomZoomOut = register(T.RandomZoomOut)
# RandomIoUCrop = register(T.RandomIoUCrop)
RandomHorizontalFlip = register(T.RandomHorizontalFlip)
Resize = register(T.Resize)
ToImageTensor = register(T.ToImageTensor)
ConvertDtype = register(T.ConvertDtype)
SanitizeBoundingBox = register(T.SanitizeBoundingBox)
RandomCrop = register(T.RandomCrop)
Normalize = register(T.Normalize)
import numpy as np
import random
from PIL import Image



@register
class SanitizeBoundingBoxX(T.SanitizeBoundingBox):
    """[BETA] Remove degenerate/invalid bounding boxes and their corresponding labels and masks.

    .. v2betastatus:: SanitizeBoundingBox transform

    This transform removes bounding boxes and their associated labels/masks that:

    - are below a given ``min_size``: by default this also removes degenerate boxes that have e.g. X2 <= X1.
    - have any coordinate outside of their corresponding image. You may want to
      call :class:`~torchvision.transforms.v2.ClampBoundingBox` first to avoid undesired removals.

    It is recommended to call it at the end of a pipeline, before passing the
    input to the models. It is critical to call this transform if
    :class:`~torchvision.transforms.v2.RandomIoUCrop` was called.
    If you want to be extra careful, you may call it after all transforms that
    may modify bounding boxes but once at the end should be enough in most
    cases.

    Args:
        min_size (float, optional) The size below which bounding boxes are removed. Default is 1.
        labels_getter (callable or str or None, optional): indicates how to identify the labels in the input.
            It can be a str in which case the input is expected to be a dict, and ``labels_getter`` then specifies
            the key whose value corresponds to the labels. It can also be a callable that takes the same input
            as the transform, and returns the labels.
            By default, this will try to find a "labels" key in the input, if
            the input is a dict or it is a tuple whose second element is a dict.
            This heuristic should work well with a lot of datasets, including the built-in torchvision datasets.
    """


    @staticmethod
    def _get_dict_or_third_tuple_entry(inputs: Any) -> Mapping[str, Any]:
        # datasets outputs may be plain dicts like {"img": ..., "labels": ..., "bbox": ...}
        # or tuples like (img, {"labels":..., "bbox": ...})
        # This hacky helper accounts for both structures.
        if isinstance(inputs, tuple):
            inputs = inputs[2]                  # change 1 to 2, to get

        if not isinstance(inputs, collections.abc.Mapping):
            raise ValueError(
                f"If labels_getter is a str or 'default', "
                f"then the input to forward() must be a dict or a tuple whose second element is a dict."
                f" Got {type(inputs)} instead."
            )
        return inputs

    @staticmethod
    def _find_labels_default_heuristic(inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        # Tries to find a "labels" key, otherwise tries for the first key that contains "label" - case insensitive
        # Returns None if nothing is found
        inputs = SanitizeBoundingBoxX._get_dict_or_third_tuple_entry(inputs)
        candidate_key = None
        with suppress(StopIteration):
            candidate_key = next(key for key in inputs.keys() if key.lower() == "labels")
        if candidate_key is None:
            with suppress(StopIteration):
                candidate_key = next(key for key in inputs.keys() if "label" in key.lower())
        if candidate_key is None:
            raise ValueError(
                "Could not infer where the labels are in the sample. Try passing a callable as the labels_getter parameter?"
                "If there are no samples and it is by design, pass labels_getter=None."
            )
        return inputs[candidate_key]
    

@register
class Compose(T.Compose):
    def __init__(self, ops) -> None:
        transforms = []
        if ops is not None:
            for op in ops:
                if isinstance(op, dict):
                    name = op.pop('type')
                    transfom = getattr(GLOBAL_CONFIG[name]['_pymodule'], name)(**op)
                    transforms.append(transfom)
                    # op['type'] = name
                elif isinstance(op, nn.Module):
                    transforms.append(op)

                else:
                    raise ValueError('')
        else:
            transforms =[EmptyTransform(), ]
 
        super().__init__(transforms=transforms)

    def forward(self, *inputs: Any) -> Any:
        # torchvision Compose wraps inputs into a tuple; we need to unpack so
        # custom transforms that expect img0, img1, target work unchanged.
        current = inputs if len(inputs) != 1 else inputs[0]
        for transform in self.transforms:
            if isinstance(current, tuple):
                current = transform(*current)
            else:
                current = transform(current)
        return current


@register
class EmptyTransform(T.Transform):
    def __init__(self, ) -> None:
        super().__init__()

    def forward(self, *inputs):
        inputs = inputs if len(inputs) > 1 else inputs[0]
        return inputs


@register
class PadToSize(T.Pad):
    _transformed_types = (
        Image.Image,
        datapoints.Image,
        datapoints.Video,
        datapoints.Mask,
        datapoints.BoundingBox,
    )
    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        sz = F.get_spatial_size(flat_inputs[0])
        h, w = self.spatial_size[0] - sz[0], self.spatial_size[1] - sz[1]
        self.padding = [0, 0, w, h]
        return dict(padding=self.padding)

    def __init__(self, spatial_size, fill=0, padding_mode='constant') -> None:
        if isinstance(spatial_size, int):
            spatial_size = (spatial_size, spatial_size)
        
        self.spatial_size = spatial_size
        super().__init__(0, fill, padding_mode)

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:        
        fill = self._fill[type(inpt)]
        padding = params['padding']
        return F.pad(inpt, padding=padding, fill=fill, padding_mode=self.padding_mode)  # type: ignore[arg-type]

    def __call__(self, *inputs: Any) -> Any:
        outputs = super().forward(*inputs)
        if len(outputs) > 1 and isinstance(outputs[1], dict):
            outputs[1]['padding'] = torch.tensor(self.padding)
        return outputs


@register
class RandomIoUCrop(T.RandomIoUCrop):
    def __init__(self, min_scale: float = 0.3, max_scale: float = 1, min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 2, sampler_options: Optional[List[float]] = None, trials: int = 40, p: float = 1.0):
        super().__init__(min_scale, max_scale, min_aspect_ratio, max_aspect_ratio, sampler_options, trials)
        self.p = p 

    def __call__(self, *inputs: Any) -> Any:
        if torch.rand(1) >= self.p:
            return inputs if len(inputs) > 1 else inputs[0]

        return super().forward(*inputs)


@register
class ConvertBox(T.Transform):
    _transformed_types = (
        datapoints.BoundingBox,
    )
    def __init__(self, out_fmt='', normalize=False) -> None:
        super().__init__()
        self.out_fmt = out_fmt
        self.normalize = normalize

        self.data_fmt = {
            'xyxy': datapoints.BoundingBoxFormat.XYXY,
            'cxcywh': datapoints.BoundingBoxFormat.CXCYWH
        }

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:  
        if self.out_fmt:
            spatial_size = inpt.spatial_size
            in_fmt = inpt.format.value.lower()
            inpt = torchvision.ops.box_convert(inpt, in_fmt=in_fmt, out_fmt=self.out_fmt)
            inpt = datapoints.BoundingBox(inpt, format=self.data_fmt[self.out_fmt], spatial_size=spatial_size)
        
        if self.normalize:
            inpt = inpt / torch.tensor(inpt.spatial_size[::-1]).tile(2)[None]

        return inpt


@register
class RandomDistortX(T.Transform):
    def __init__(self,
                 prob: float = 0.8,
                 brightness: Tuple[float, float, float] = (0.5, 1.5, 0.5),
                 contrast: Tuple[float, float, float] = (0.5, 1.5, 0.5),
                 saturation: Tuple[float, float, float] = (0.5, 1.5, 0.5),
                 hue: Tuple[float, float, float] = (-18.0, 18.0, 0.5),
                 count: int = 4):
        super().__init__()
        self.prob = prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.count = count

    def _apply_hue(self, img: np.ndarray) -> np.ndarray:
        low, high, prob = self.hue
        if random.random() < prob:
            return img
        delta = np.random.uniform(low, high)
        u = np.cos(delta * np.pi / 180)
        w = np.sin(delta * np.pi / 180)
        bt = np.array([[1, 0, 0], [0, u, -w], [0, w, u]], dtype=np.float32)
        tyiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.321],
                         [0.211, -0.523, 0.311]], dtype=np.float32)
        ityiq = np.array([[1.0, 0.956, 0.621], [1.0, -0.272, -0.647],
                          [1.0, -1.107, 1.705]], dtype=np.float32)
        t = (ityiq @ bt @ tyiq).T
        return np.clip(img @ t, 0, 255)

    def _apply_saturation(self, img: np.ndarray) -> np.ndarray:
        low, high, prob = self.saturation
        if random.random() < prob:
            return img
        delta = np.random.uniform(low, high)
        gray = (img * np.array([[[0.299, 0.587, 0.114]]], dtype=np.float32)).sum(axis=2, keepdims=True)
        return np.clip(img * delta + gray * (1 - delta), 0, 255)

    def _apply_contrast(self, img: np.ndarray) -> np.ndarray:
        low, high, prob = self.contrast
        if random.random() < prob:
            return img
        delta = np.random.uniform(low, high)
        return np.clip(img * delta, 0, 255)

    def _apply_brightness(self, img: np.ndarray) -> np.ndarray:
        low, high, prob = self.brightness
        if random.random() < prob:
            return img
        delta = np.random.uniform(low, high)
        return np.clip(img + delta * 255, 0, 255)

    def _process(self, img: Image.Image, order: List[Callable[[np.ndarray], np.ndarray]]) -> Image.Image:
        arr = np.asarray(img).astype(np.float32)
        for func in order:
            arr = func(arr)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def forward(self, img0, img1, target):
        if random.random() > self.prob:
            return img0, img1, target
        funcs = [self._apply_brightness, self._apply_contrast, self._apply_saturation, self._apply_hue]
        random.shuffle(funcs)
        funcs = funcs[:self.count]
        return self._process(img0, funcs), self._process(img1, funcs), target


@register
class RandomExpandX(T.Transform):
    def __init__(self, max_ratio: float = 2.0, fill_value: Sequence[float] = (123.675, 116.28, 103.53), prob: float = 0.5):
        super().__init__()
        self.max_ratio = max_ratio
        self.fill_value = tuple(int(v) for v in fill_value)
        self.prob = prob

    def forward(self, img0, img1, target):
        if self.max_ratio <= 1.0 or random.random() > self.prob:
            return img0, img1, target
        w, h = img0.size
        ratio = random.uniform(1.0, self.max_ratio)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        if new_w == w and new_h == h:
            return img0, img1, target
        offset_x = random.randint(0, new_w - w)
        offset_y = random.randint(0, new_h - h)
        canvas0 = Image.new("RGB", (new_w, new_h), self.fill_value)
        canvas1 = Image.new("RGB", (new_w, new_h), self.fill_value)
        canvas0.paste(img0, (offset_x, offset_y))
        canvas1.paste(img1, (offset_x, offset_y))
        boxes = target.get("boxes", None)
        if boxes is not None and boxes.numel() > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            boxes[:, 0::2] += offset_x
            boxes[:, 1::2] += offset_y
            target['boxes'] = datapoints.BoundingBox(
                boxes,
                format=datapoints.BoundingBoxFormat.XYXY,
                spatial_size=(new_h, new_w))
            if 'area' in target:
                wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
                target['area'] = wh[:, 0] * wh[:, 1]
        return canvas0, canvas1, target


@register
class RandomCropX(T.Transform):
    def __init__(self,
                 thresholds: Sequence[float] = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9),
                 scaling: Tuple[float, float] = (0.3, 1.0),
                 aspect_ratio: Tuple[float, float] = (0.5, 2.0),
                 num_attempts: int = 50,
                 prob: float = 0.8):
        super().__init__()
        self.thresholds = list(thresholds)
        self.scaling = scaling
        self.aspect_ratio = aspect_ratio
        self.num_attempts = num_attempts
        self.prob = prob

    def forward(self, img0, img1, target):
        if random.random() > self.prob:
            return img0, img1, target
        w, h = img0.size
        boxes = target.get("boxes", None)
        if boxes is None or boxes.numel() == 0:
            return img0, img1, target
        boxes_np = torch.as_tensor(boxes).numpy()
        thresholds = self.thresholds + ['no_crop']
        random.shuffle(thresholds)
        for thresh in thresholds:
            if thresh == 'no_crop':
                break
            for _ in range(self.num_attempts):
                scale = random.uniform(*self.scaling)
                aspect = random.uniform(*self.aspect_ratio)
                crop_h = int(h * scale / math.sqrt(aspect))
                crop_w = int(w * scale * math.sqrt(aspect))
                crop_h = min(max(crop_h, 1), h - 1)
                crop_w = min(max(crop_w, 1), w - 1)
                if crop_w <= 0 or crop_h <= 0:
                    continue
                x = random.randint(0, w - crop_w)
                y = random.randint(0, h - crop_h)
                crop_box = np.array([x, y, x + crop_w, y + crop_h], dtype=np.float32)
                iou = self._iou_matrix(boxes_np, crop_box[None, :])
                if iou.size == 0 or iou.max() < thresh:
                    continue
                centers = (boxes_np[:, :2] + boxes_np[:, 2:]) / 2
                mask = (centers[:, 0] >= crop_box[0]) & (centers[:, 0] <= crop_box[2]) & \
                       (centers[:, 1] >= crop_box[1]) & (centers[:, 1] <= crop_box[3])
                if not mask.any():
                    continue
                new_boxes = boxes_np.copy()
                new_boxes[:, :2] = np.maximum(new_boxes[:, :2], crop_box[:2])
                new_boxes[:, 2:] = np.minimum(new_boxes[:, 2:], crop_box[2:])
                new_boxes[:, :2] -= crop_box[:2]
                new_boxes[:, 2:] -= crop_box[:2]
                new_boxes = new_boxes[mask]
                labels = target['labels'][mask]
                img0 = img0.crop((x, y, x + crop_w, y + crop_h))
                img1 = img1.crop((x, y, x + crop_w, y + crop_h))
                new_boxes_t = torch.from_numpy(new_boxes).to(torch.float32)
                target['boxes'] = datapoints.BoundingBox(
                    new_boxes_t,
                    format=datapoints.BoundingBoxFormat.XYXY,
                    spatial_size=(crop_h, crop_w))
                target['labels'] = labels
                if 'area' in target:
                    wh = (new_boxes_t[:, 2:] - new_boxes_t[:, :2]).clamp(min=0)
                    target['area'] = wh[:, 0] * wh[:, 1]
                return img0, img1, target
        return img0, img1, target

    @staticmethod
    def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        tl = np.maximum(a[:, None, :2], b[:, :2])
        br = np.minimum(a[:, None, 2:], b[:, 2:])
        inter = np.prod(np.clip(br - tl, a_min=0, a_max=None), axis=2)
        area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
        area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
        return inter / (area_a[:, None] + area_b - inter + 1e-10)


@register
class RandomResizeX(T.Transform):
    def __init__(self, target_size: Sequence[int]):
        super().__init__()
        self.target_size = list(target_size)

    def forward(self, img0, img1, target):
        size = random.choice(self.target_size)
        w, h = img0.size
        if w == size and h == size:
            return img0, img1, target
        img0 = img0.resize((size, size), Image.BILINEAR)
        img1 = img1.resize((size, size), Image.BILINEAR)
        boxes = target.get('boxes', None)
        if boxes is not None and boxes.numel() > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32).clone()
            scale_x = size / w
            scale_y = size / h
            boxes[:, 0::2] *= scale_x
            boxes[:, 1::2] *= scale_y
            target['boxes'] = datapoints.BoundingBox(
                boxes,
                format=datapoints.BoundingBoxFormat.XYXY,
                spatial_size=(size, size))
            if 'area' in target:
                wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
                target['area'] = wh[:, 0] * wh[:, 1]
        return img0, img1, target
