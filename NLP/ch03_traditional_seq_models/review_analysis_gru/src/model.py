import torch
import torch.nn as nn

from config import *

# 自定义神经网络类（LSTMLM）
class ReviewAnalysisModel(nn.Module):
    def __init__(self, vocab_size, padding_idx):
        super().__init__()
        # 词嵌入层
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=EMBEDDING_DIM, padding_idx=padding_idx)
        # GRU层
        self.gru = nn.GRU(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_SIZE, batch_first=True)
        # 全连接层
        self.fc = nn.Linear(in_features=HIDDEN_SIZE, out_features=1)
    # 前向传播，传入x形状 (N, L)
    def forward(self, x):
        # 词嵌入层，输出形状 (N, L, embedding_dim)
        embeded = self.embedding(x)
        # print("词嵌入层输出形状：", embeded.shape)

        # GRU层，output 形状 (N, L, hidden_size)
        output, _ = self.gru(embeded)
        # print("LSTM层输出形状：", output.shape)

        # 从 output 中提取最后一个时间步的输出状态，作为最终特征，形状 (N, hidden_size)
        # 所有的索引号构成列表
        indices = torch.arange( output.shape[0] )
        # 所有样本的真实长度构成列表
        lengths = (x != self.embedding.padding_idx).sum(dim=1)

        # 列表索引，取出每个样本的真实最后一个时间步的特征
        last_hidden_state = output[indices, lengths - 1]

        # print("全连接层输入形状：", last_hidden_state.shape)

        # 全连接层，输出形状 (N, 1) → (N, )
        result = self.fc(last_hidden_state).squeeze(-1)

        return result

if __name__ == '__main__':
    vocab_size = 9388
    batch_size = BATCH_SIZE

    # 定义数据
    input = torch.randint(0, vocab_size, (batch_size, 5))

    # 创建模型
    model = ReviewAnalysisModel(vocab_size=vocab_size, padding_idx=0)

    # 前向传播
    output = model(input)
    print("输出形状为：", output.shape)
