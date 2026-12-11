import jieba
from tqdm import tqdm

from config import *

# 自定义分词器
class JiebaTokenizer():
    # 定义类属性
    unk_token = UNK_TOKEN
    # 初始化，基于词表构建分词器对象
    def __init__(self, vocab_list):
        self.vocab_size = len(vocab_list)
        self.id2word = vocab_list
        self.word2id = {word:id for id, word in enumerate(vocab_list)}
        # 定义特殊token及其id
        # self.unk_token = UNK_TOKEN
        self.unk_id = self.word2id[self.unk_token]

    # 定义工厂方法，从文件中加载词表，创建一个分词器对象
    @classmethod
    def from_vocab(cls, vocab_file_path):
        # 打开文件，获取词表
        with open( vocab_file_path, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)

    # 根据语料句子，创建词表，并保存为文件
    @classmethod
    def build_vocab(cls, vocab_file_path, sentences):
        vocab_set = set()
        for sentence in tqdm(sentences, desc="构建词表"):
            vocab_set.update(jieba.lcut(sentence))

        # 增加特殊token：未登录词
        id2word = [cls.unk_token] + list(vocab_set)
        print(f"词表大小：{len(id2word)}")

        # 保存词表
        with open(vocab_file_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(id2word))

    # 分词方法（静态方法）
    @staticmethod
    def tokenize(text):
        return jieba.lcut(text)

    # 编码方法（id化）
    def encode(self, text):
        tokens = self.tokenize(text)
        ids = [ self.word2id.get(token, self.unk_id) for token in tokens ]
        return ids

if __name__ == '__main__':
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)
    print("词表大小：", tokenizer.vocab_size)
    print(f"UNK符号：{tokenizer.unk_token}, id: {tokenizer.unk_id}")

    text = "自然语言处理"
    ids = tokenizer.encode(text)
    print(ids)
