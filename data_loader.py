import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple


class SequenceNPYDataset(Dataset):
    """
    针对存储为 .npy 文件的序列数据的懒加载数据集。
    .npy 文件每一行是一个字符串序列（如器件/节点名），已用 'TRUNCATE' 补齐到固定长度。

    本数据集：
    - 使用 np.load(..., mmap_mode='r')，避免一次性将整个文件加载到内存
    - 通过传入的 stoi 映射，动态将字符串编码为整数 id
    - 返回 (x, y)，其中 x = seq[:-1]，y = seq[1:]
    """

    def __init__(self, npy_path: str, stoi: Dict[str, int]):
        self.data = np.load(npy_path, mmap_mode='r')  # 形状：(N, L)，数据类型通常为字符串
        self.stoi = stoi    # 字符串到整数的映射
        # 快速路径：缓存 TRUNCATE 的 id，避免每次查找字典
        self._truncate_id = stoi.get('TRUNCATE', 0)

    def __len__(self) -> int:
        return len(self.data)  # 返回样本数量

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.data[idx]  # numpy 字符串数组，形状为 (L,)
        L = seq.shape[0]

        # 用 numpy.fromiter 高效编码为整数 id（避免 Python 层列表开销）
        ids = np.fromiter(
            (self.stoi.get(tok, self._truncate_id) for tok in seq),
            dtype=np.int64,
            count=L,
        )

        # x:[:-1], y:[1:]
        x = torch.from_numpy(ids[:-1].copy()).long()
        y = torch.from_numpy(ids[1:].copy()).long()
        return x, y


def create_dataloaders(
    train_npy: str,
    val_npy: str,
    stoi: Dict[str, int],
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
):
    """
    用于创建高效内存的数据加载器（DataLoader），用于训练和验证。
    Windows 下建议 num_workers=0，除非你已设置好多进程启动保护。
    """
    train_ds = SequenceNPYDataset(train_npy, stoi)
    val_ds = SequenceNPYDataset(val_npy, stoi)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )

    return train_loader, val_loader
