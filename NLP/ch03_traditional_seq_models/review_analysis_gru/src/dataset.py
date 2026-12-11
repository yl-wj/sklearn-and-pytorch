import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from config import *

# 自定义数据集类
class ReviewAnalysisDataset(Dataset):
    def __init__(self, file_path):
        self.dataset = pd.read_json(file_path, lines=True).to_dict(orient="records")

    def __len__(self):
        return len(self.dataset)

    # 获取元素，直接转换为Tensor
    def __getitem__(self, idx):
        input = torch.tensor(self.dataset[idx]['review'])
        target = torch.tensor(self.dataset[idx]['label']).float()
        return input, target

# 定义函数：获取数据加载器对象（DataLoader）通用方法
def get_dataloader(train=True):
    file_path = PROCESSED_DATA_DIR / (TRAIN_DATA_FILE if train else TEST_DATA_FILE)
    dataset = ReviewAnalysisDataset(file_path)

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    return dataloader

if __name__ == '__main__':
    train_dataloader = get_dataloader()
    test_dataloader = get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for input, target in train_dataloader:
        print(input.size(), target.size())
        break

    test_iter = iter(test_dataloader)
    input, target = next(test_iter)
    print(input.shape, target.shape)