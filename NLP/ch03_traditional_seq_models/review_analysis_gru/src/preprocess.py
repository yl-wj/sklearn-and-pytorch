# 目标：读取原始数据，转换为真正的训练数据和测试数据，并保存成jsonl文件

import pandas as pd
from sklearn.model_selection import train_test_split    # 划分数据集
from tqdm import tqdm

from config import *
from tokenizer import JiebaTokenizer

# 预处理函数
def preprocess():
    print("开始数据预处理...")
    # 1. 读取数据文件
    df = pd.read_csv(RAW_DATA_DIR/RAW_DATA_FILE, encoding='utf-8')
    # print(df.head())

    # 2. 数据提取和清洗
    df = df.drop("cat", axis=1).dropna()

    # 3. 划分数据集（训练和测试的语料）
    train_df, test_df = train_test_split(df, test_size=TEST_RATE, stratify=df['label'])

    # 4. 根据训练集，构建词表，并保存成文件
    JiebaTokenizer.build_vocab(MODELS_DIR/VOCAB_FILE, sentences=train_df['review'].tolist())

    # 5. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)

    # 6. 构建数据集
    encode_fn = lambda text: tokenizer.encode(text, SEQ_LEN)
    train_df['review'] = train_df['review'].apply(encode_fn)
    test_df['review'] = test_df['review'].apply(encode_fn)

    # 7. 保存数据集到文件
    train_df.to_json(PROCESSED_DATA_DIR/TRAIN_DATA_FILE, orient='records', lines=True)
    test_df.to_json(PROCESSED_DATA_DIR/TEST_DATA_FILE, orient='records', lines=True)

    print("数据预处理完成！")

if __name__ == '__main__':
    preprocess()