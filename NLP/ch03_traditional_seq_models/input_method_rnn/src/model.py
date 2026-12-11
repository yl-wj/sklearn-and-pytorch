import torch
import torch.nn as nn

from config import *

# 自定义神经网络类（RNNLM）
class InputMethodRNNLM(nn.Module):
    def __init__(self, vocab_size):
        super(InputMethodRNNLM, self).__init__()
        # 词嵌入层
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=EMBEDDING_DIM)
        # RNN层
        self.rnn = nn.RNN(input_size=EMBEDDING_DIM, hidden_size=HIDDEN_SIZE, batch_first=True)
        # 全连接层
        self.fc = nn.Linear(in_features=HIDDEN_SIZE, out_features=vocab_size)
    # 前向传播，传入x形状 (N, L)
    def forward(self, x):
        # 词嵌入层，输出形状 (N, L, embedding_dim)
        embeded = self.embedding(x)
        # print("词嵌入层输出形状：", embeded.shape)

        # RNN层，output 形状 (N, L, hidden_size)
        output, _ = self.rnn(embeded)
        # print("RNN层输出形状：", output.shape)

        # 从 output 中提取最后一个时间步的输出状态，作为最终特征，形状 (N, hidden_size)
        last_hidden_state = output[:, -1, :]
        # print("全连接层输入形状：", last_hidden_state.shape)

        # 全连接层
        result = self.fc(last_hidden_state)

        return result

if __name__ == '__main__':
    vocab_size = 9388
    batch_size = BATCH_SIZE

    # 定义数据
    input = torch.randint(0, vocab_size, (batch_size, 5))

    # 创建模型
    model = InputMethodRNNLM(vocab_size=vocab_size)

    # 前向传播
    output = model(input)
    print("输出形状为：", output.shape)
