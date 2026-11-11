import torch
from torch import nn,optim
import re
from torch.utils.data import Dataset, DataLoader


def preprocess(file_path):
    char_set = set()
    poems = []
    with open(file_path,'r',encoding='utf-8') as f:


        for line in f.readlines():
            line = re.sub(r'[，。！？“”、]','',line).strip()
            char_set.update(list(line))
            poems.append(list(line))

    #构建词表

    id2word =list(char_set) + ['<UNK>']
    word2id = {word:id for id,word in enumerate(id2word)}
    #语料id化
    poems_id = []
    for poem in poems:
        poem_id = [word2id[word] for word in poem]
        poems_id.append(poem_id)




    # print(char_set)

    # print(poems)
    return id2word,poems_id,word2id


id2word,poems_id,word2id = preprocess(r"D:\文件\大模型学习笔记\深度学习\data\poems.txt")
# print(len(id2word))
# print(len(poems_id))
# print(len(word2id))



#数据集划分
class PoemDataset(Dataset):
    def __init__(self,poems_id,seq_len):
        self.poems_id = poems_id
        self.seq_len = seq_len
        self.dataset = []
        for poem in poems_id:

            for i in range(len(poem)-self.seq_len):
                x = poem[i:i+self.seq_len]
                y = poem[i+1:i+1+self.seq_len]
                self.dataset.append((x,y))


    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, index):
        x =torch.tensor(self.dataset[index][0])
        y = torch.tensor(self.dataset[index][1])
        return x,y


dataset = PoemDataset(poems_id,seq_len=24)
# print(len(dataset))
# print(dataset[0])

#构建模型

class poetryModel(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size,num_layers=1):
        super().__init__()
        #嵌入层
        self.embed = nn.Embedding(vocab_size,embedding_dim)
        #RNN层
        self.rnn = nn.RNN(input_size= embedding_dim,hidden_size=hidden_size,num_layers=num_layers,batch_first=True)
        #全连接层
        self.fc = nn.Linear(hidden_size,vocab_size)


    #前向传播
    def forward(self,input,hx=None):
        embed = self.embed(input)
        output,hn = self.rnn(embed,hx)
        output = self.fc(output)
        return output

model = poetryModel(len(id2word),embedding_dim=128,hidden_size=256,num_layers=2)

input = torch.tensor(dataset[0][0].detach().clone().unsqueeze(0))
output = model(input)
# print(input.shape)
# print(output.shape)



#初始化相关操作
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model.to(device)

lr = 1e-3
batch_size = 32
epochs = 20
#损失函数和优化器
loss_fn = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(),lr=lr)

dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=True)

#模型训练
model.train()
for epoch in range(epochs):
    loss_train = 0

    for batch_index,(x,y) in enumerate(dataloader):
        x = x.to(device)
        y = y.to(device)
        #前向传播
        output = model(x)
        output = output.transpose(1,2)
        loss = loss_fn(output,y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        loss_train += loss.item() * x.shape[0]
        #进度条



    this_train_loss = loss_train / len(dataset)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {this_train_loss:.4f}")


# 6. 生成新诗（预测推理）
def generate_poem(model, start_token, line_num=4, len = 7):
    model.eval()

    # 用列表保存生成的诗
    poem = []
    # 定义当前句诗的剩余字数
    current_len = len

    # 6.1 准备输入数据
    start_id = word2id.get(start_token, word2id["<UNK>"])
    if start_id != word2id["<UNK>"]:
        current_len -= 1
        poem.append(start_token)
    # 转换成二维张量(N, L)
    input = torch.tensor([[start_id]]).to(device)

    # 6.2 循环生成诗中的每一个字
    with torch.no_grad():
        # 遍历每一行
        for l in range(line_num):
            # 遍历当前行的两句
            for i in ["，", "。\n"]:
                # 遍历当前句，生成每个字
                while current_len > 0:
                    # 前向传播
                    output = model(input)
                    # 转换成概率
                    proba = torch.softmax(output[0, 0], dim=-1)
                    # 按概率选取下一个字的id，得到长度为1的列表（tensor）
                    next_id = torch.multinomial(proba, 1)
                    # 得到对应字，加入到列表
                    poem.append( id2word[next_id.item()] )
                    # 为下次循环做准备
                    current_len -= 1
                    input = next_id.unsqueeze(0)
                # 本句完成，加上标点
                poem.append( i )
                current_len = len
    return "".join(poem)

for i in range(10):
    poem = generate_poem(model, "一")
    print(poem)









