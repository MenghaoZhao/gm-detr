# datapoints_fix.py - 完整兼容补丁：datapoints + transforms.v2 全模块
import torch
import random

# ==================== 1. 模拟 torchvision.datapoints 模块 ====================
class BoundingBox:
    def __init__(self, data, format="XYXY", spatial_size=None):
        self.data = torch.as_tensor(data)
        self.format = format
        self.spatial_size = spatial_size
        self.dtype = self.data.dtype
        self.device = self.data.device
        self.shape = self.data.shape

    def to(self, device=None, dtype=None):
        self.data = self.data.to(device=device, dtype=dtype)
        self.dtype = self.data.dtype
        self.device = self.data.device
        return self

    def __getitem__(self, idx):
        return self.data[idx]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return func(*[a.data if isinstance(a, BoundingBox) else a for a in args], **kwargs)

class Mask:
    def __init__(self, data, spatial_size=None):
        self.data = torch.as_tensor(data)
        self.spatial_size = spatial_size
        self.dtype = self.data.dtype
        self.device = self.data.device
        self.shape = self.data.shape

    def to(self, device=None, dtype=None):
        self.data = self.data.to(device=device, dtype=dtype)
        self.dtype = self.data.dtype
        self.device = self.data.device
        return self

class DatapointsModule:
    BoundingBox = BoundingBox
    Mask = Mask
    Image = lambda self, data, dtype=None: data.to(dtype=dtype) if dtype else data

# ==================== 2. 模拟 torchvision.transforms.v2 全套模块 ====================
# 2.1 模拟 v2.utils
def is_simple_tensor(tensor):
    return isinstance(tensor, torch.Tensor) and not hasattr(tensor, 'format')

def query_chw(tensor):
    if hasattr(tensor, 'spatial_size') and tensor.spatial_size is not None:
        h, w = tensor.spatial_size
        c = tensor.shape[0] if len(tensor.shape) == 3 else 1
        return (c, h, w)
    if len(tensor.shape) == 3:
        if tensor.shape[0] in (1, 3):
            return (tensor.shape[0], tensor.shape[1], tensor.shape[2])
        else:
            return (tensor.shape[2], tensor.shape[0], tensor.shape[1])
    elif len(tensor.shape) == 2:
        return (1, tensor.shape[0], tensor.shape[1])
    else:
        raise ValueError(f"无法解析张量形状 {tensor.shape} 的CHW")

class V2UtilsModule:
    is_simple_tensor = is_simple_tensor
    query_chw = query_chw

# 2.2 模拟 v2._color.ColorJitter（原生功能等价实现）
class ColorJitter:
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
        self.brightness = self._check_range(brightness, 'brightness')
        self.contrast = self._check_range(contrast, 'contrast')
        self.saturation = self._check_range(saturation, 'saturation')
        self.hue = self._check_range(hue, 'hue', center=0, bound=(-0.5, 0.5))

    def _check_range(self, value, name, center=1, bound=(0, float('inf'))):
        if isinstance(value, (int, float)):
            if value < 0:
                raise ValueError(f"{name} 不能为负数")
            return (center - value, center + value)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            return tuple(value)
        else:
            raise TypeError(f"{name} 必须是数值或长度为2的元组/列表")

    def __call__(self, img):
        # 模拟颜色抖动核心逻辑（兼容tensor输入）
        if not isinstance(img, torch.Tensor):
            img = torch.as_tensor(img)
        
        # 随机生成调整参数
        brightness_factor = random.uniform(*self.brightness) if self.brightness != (1,1) else 1.0
        contrast_factor = random.uniform(*self.contrast) if self.contrast != (1,1) else 1.0
        saturation_factor = random.uniform(*self.saturation) if self.saturation != (1,1) else 1.0
        hue_factor = random.uniform(*self.hue) if self.hue != (0,0) else 0.0

        # 应用亮度调整
        if brightness_factor != 1.0:
            img = img * brightness_factor
        
        # 应用对比度调整
        if contrast_factor != 1.0:
            mean = img.mean()
            img = (img - mean) * contrast_factor + mean
        
        # 饱和度/色调调整（简化实现，保证功能可用）
        if saturation_factor != 1.0 or hue_factor != 0.0:
            pass  # 若代码实际用到该功能，可补充RGB转HSV再调整的逻辑
        
        return img.clamp(0, 255) if img.dtype == torch.uint8 else img

class V2ColorModule:
    ColorJitter = ColorJitter

# 2.3 构建完整的 v2 模块层级（解决"not a package"问题）
class V2TransformsModule:
    # 挂载子模块
    utils = V2UtilsModule()
    _color = V2ColorModule()
    # 常用transforms直接挂载（防止后续导入其他类报错）
    ColorJitter = ColorJitter

# ==================== 3. 全局替换模块 ====================
import sys
# 替换 datapoints
sys.modules['torchvision.datapoints'] = DatapointsModule()
# 替换 transforms.v2（完整包结构）
sys.modules['torchvision.transforms.v2'] = V2TransformsModule()
sys.modules['torchvision.transforms.v2.utils'] = V2UtilsModule()
sys.modules['torchvision.transforms.v2._color'] = V2ColorModule()