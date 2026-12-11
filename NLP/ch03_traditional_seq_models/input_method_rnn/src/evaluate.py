import torch
from tqdm import tqdm

from predict import predict_topk
from config import *
from model import InputMethodRNNLM
from dataset import get_dataloader
from tokenizer import JiebaTokenizer

# 评估核心逻辑，返回top1和top5的准确率
def evaluate(model, dataloader, device):
    model.eval()
    # 统计个数
    total_count = 0
    top1_acc_count = 0
    top5_acc_count = 0
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc='评估'):
            inputs, targets = inputs.to(device), targets.to(device)
            # 前向传播，直接调用预测方法，得到top5 ids
            top5_ids = predict_topk(model, inputs, k=5)
            # 考察评价指标，统计top1和top5准确个数
            for target_id, top5_id in zip(targets, top5_ids):
                total_count += 1
                # 统计top1正确个数
                if target_id == top5_id[0]:
                    top1_acc_count += 1
                # 统计top5正确个数
                if target_id in top5_id:
                    top5_acc_count += 1
    top1_acc = top1_acc_count / total_count
    top5_acc = top5_acc_count / total_count
    return top1_acc, top5_acc

# 运行评估流程
def run_evaluate():
    # 1. 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)
    print("词表加载成功！")

    # 3. 加载模型
    model = InputMethodRNNLM(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / BEST_MODEL))
    print("模型加载成功！")

    # 4. 定义测试集加载器
    test_dataloader = get_dataloader(train=False)

    # 5. 调用评估逻辑
    top1_acc, top5_acc = evaluate(model, test_dataloader, device)
    print("评估结果：")
    print("top1_acc: {:.6f}%".format(top1_acc * 100))
    print("top5_acc: {:.6f}%".format(top5_acc * 100))

if __name__ == '__main__':
    run_evaluate()