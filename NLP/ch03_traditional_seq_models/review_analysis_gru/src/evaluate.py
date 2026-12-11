import torch
from tqdm import tqdm

from predict import predict_batch
from config import *
from model import ReviewAnalysisModel
from dataset import get_dataloader
from tokenizer import JiebaTokenizer

# 评估核心逻辑，返回top1和top5的准确率
def evaluate(model, dataloader, device):
    model.eval()
    # 统计个数
    total_count = 0
    acc_count = 0
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc='评估'):
            inputs, targets = inputs.to(device), targets.to(device)
            # 前向传播，直接调用预测方法，得到一组预测概率
            batch_proba = predict_batch(model, inputs)
            # 考察评价指标，统计top1和top5准确个数
            for target, proba in zip(targets, batch_proba):
                total_count += 1
                # 将概率转化为预测分类
                result = 1 if proba > 0.5 else 0
                # 累计预测正确个数
                if result == target:
                    acc_count += 1
    acc = acc_count / total_count
    return acc

# 运行评估流程
def run_evaluate():
    # 1. 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)
    print("词表加载成功！")

    # 3. 加载模型
    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size, padding_idx=tokenizer.pad_id).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / BEST_MODEL))
    print("模型加载成功！")

    # 4. 定义测试集加载器
    test_dataloader = get_dataloader(train=False)

    # 5. 调用评估逻辑
    acc = evaluate(model, test_dataloader, device)
    print("评估结果：")
    print("预测准确率: {:.6f}%".format(acc * 100))

if __name__ == '__main__':
    run_evaluate()