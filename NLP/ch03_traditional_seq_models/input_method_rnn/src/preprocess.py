# 目标：读取原始数据，转换为真正的训练数据和测试数据，并保存成jsonl文件

import pandas as pd
import jieba
from sklearn.model_selection import train_test_split    # 划分数据集
from tqdm import tqdm

from config import *

# 定义函数：传入语料和word2id，构建数据集
def build_dataset(sentences, word2id):
    dataset = []    # 字典对象的列表，保存每一对{input, target}
    # 1. 分词，id化：得到id列表（一句话）的列表
    sentences_id = [ [ word2id.get(token, word2id[UNK_TOKEN]) for token in jieba.lcut(sentence) ] for sentence in sentences ]

    # 2. 构建数据集，每个元素为 {'input':[id1, id2, id3, id4, id5], 'target': idt}
    for sentence_id_list in tqdm(sentences_id, desc="构建数据集"):
        # 遍历这句话的id列表
        for i in range(len(sentence_id_list) - SEQ_LEN):
            input = sentence_id_list[i:i+SEQ_LEN]
            target = sentence_id_list[i+SEQ_LEN]
            dataset.append({'input': input, 'target': target})

    return dataset

# 预处理函数
def preprocess():
    print("开始数据预处理...")
    # 1. 读取数据文件
    df = pd.read_json(RAW_DATA_DIR/RAW_DATA_FILE, lines=True).sample(frac=0.1)
    # print(df.head())

    # 2. 提取所有句子（原始语料）
    sentences = []
    for dialog in df['dialog']:
        for sentence in dialog:
            # 对于每一句话，去掉userX:
            sentences.append(sentence.split('：')[1])
    print(f"句子总数：{len(sentences)}")

    # 3. 先划分数据集（训练和测试的语料）
    train_sentences, test_sentences = train_test_split(sentences, test_size=TEST_RATE)

    # 4. 根据训练集，构建词表
    vocab_set = set()
    for sentence in tqdm(train_sentences, desc="构建词表"):
        vocab_set.update( jieba.lcut(sentence) )

    # 增加特殊token：未登录词
    id2word = [UNK_TOKEN] + list(vocab_set)
    word2id = {word:id for id, word in enumerate(id2word)}

    print(f"词表大小：{len(id2word)}")

    # 5. 保存词表
    with open(MODELS_DIR/VOCAB_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(id2word))

    # 6. 构建数据集
    train_dataset = build_dataset(train_sentences, word2id)
    test_dataset = build_dataset(test_sentences, word2id)

    # 7. 保存数据集到文件
    pd.DataFrame(train_dataset).to_json(PROCESSED_DATA_DIR/TRAIN_DATA_FILE, orient='records', lines=True)
    pd.DataFrame(test_dataset).to_json(PROCESSED_DATA_DIR/TEST_DATA_FILE, orient='records', lines=True)

    print("数据预处理完成！")

if __name__ == '__main__':
    preprocess()