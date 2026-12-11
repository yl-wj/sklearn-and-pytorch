import time

import torch
from torch import nn, optim
from tqdm import tqdm

from dataset import get_dataloader
from model import ReviewAnalysisModel
from config import *
from tokenizer import JiebaTokenizer

from torch.utils.tensorboard import SummaryWriter

# 定义函数：训练一个epoch，返回平均损失
def train_one_epoch(model, device, dataloader, loss_fn, optimizer):
    model.train()
    total_loss = 0
    # 按批次迭代训练集数据
    for inputs, targets in tqdm(dataloader, desc="训练"):
        inputs, targets = inputs.to(device), targets.to(device)
        # 前向传播
        outputs = model(inputs)
        # 计算损失
        loss = loss_fn(outputs, targets)
        # 反向传播，计算梯度
        loss.backward()
        # 更新参数
        optimizer.step()
        # 梯度清零
        optimizer.zero_grad()

        # 累加损失
        total_loss += loss.item()
    return total_loss / len(dataloader)

# 训练流程
def train():
    # 1. 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 构建数据集加载器
    train_loader = get_dataloader()

    # 3. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)

    # 4. 定义模型
    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size, padding_idx=tokenizer.pad_id)
    model.to(device)

    # 5. 定义损失函数
    loss_fn = nn.BCEWithLogitsLoss()

    # 6. 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 定义一个写入器
    writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

    # 7. 开始训练
    min_loss = float('inf')
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}: ")
        train_loss = train_one_epoch(model=model, device=device, dataloader=train_loader, loss_fn=loss_fn, optimizer=optimizer)
        print(f"Train Loss: {train_loss}")

        writer.add_scalar('Loss/train', train_loss, epoch)

        # 判断是否需要保存模型
        if train_loss < min_loss:
            state_dict = model.state_dict()
            torch.save(state_dict, MODELS_DIR/BEST_MODEL)
            min_loss = train_loss
            print("模型保存成功！")

    writer.close()

if __name__ == '__main__':
    train()