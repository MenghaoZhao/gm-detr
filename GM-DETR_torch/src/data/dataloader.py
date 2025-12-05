import torch 
import torch.utils.data as data

from src.core import register


__all__ = ['DataLoader']


@register
class DataLoader(data.DataLoader):
    __inject__ = ['dataset', 'collate_fn']

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for n in ['dataset', 'batch_size', 'num_workers', 'drop_last', 'collate_fn']:
            format_string += "\n"
            format_string += "    {0}: {1}".format(n, getattr(self, n))
        format_string += "\n)"
        return format_string



@register
def default_collate_fn(items):
    '''default collate_fn
    '''    
    return torch.cat([x[0][None] for x in items], dim=0), [x[1] for x in items]

@register
def default_collate_fn_X(items):
    '''default collate_fn_X
    '''
    max_h0 = max(img0.shape[1] for img0, _, _ in items)
    max_w0 = max(img0.shape[2] for img0, _, _ in items)
    max_h1 = max(img1.shape[1] for _, img1, _ in items)
    max_w1 = max(img1.shape[2] for _, img1, _ in items)

    def pad_to(tensor, target_h, target_w):
        pad_h = target_h - tensor.shape[1]
        pad_w = target_w - tensor.shape[2]
        if pad_h == 0 and pad_w == 0:
            return tensor
        return torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h))

    imgs0 = torch.cat([pad_to(x[0], max_h0, max_w0)[None] for x in items], dim=0)
    imgs1 = torch.cat([pad_to(x[1], max_h1, max_w1)[None] for x in items], dim=0)
    return imgs0, imgs1, [x[2] for x in items]