import torch
from model import ReviewAnalysisModel
from config import *
from tokenizer import JiebaTokenizer

# 预测核心逻辑：模型前向传播，得到一批数据的预测概率
def predict_batch(model, inputs):
    model.eval()
    with torch.no_grad():
        # 前向传播，得到输出形状 (N, vocab_size)
        outputs = model(inputs)
    # 转换为正类概率，形状 (N, )
    proba = torch.sigmoid(outputs)

    return proba.tolist()

# 预测函数：传入一串文本，得到接下来最可能的5个词
def predict(text, model, tokenizer, device):

    # 1. 处理文本，得到模型输入
    # 1.1 分词、id化
    ids = tokenizer.encode(text, seq_len=SEQ_LEN)
    # 1.2 转换为Tensor，形状 (N=1, L)
    inputs = torch.tensor([ids]).to(device)

    # 2. 调用核心预测逻辑
    result = predict_batch(model, inputs)

    return result[0]

# 调用预测逻辑的应用程序
def run_predict():
    # 1. 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)
    print("词表加载成功！")

    # 3. 加载模型
    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size, padding_idx=tokenizer.pad_id).to(device)
    state_dict = torch.load(MODELS_DIR/BEST_MODEL)
    model.load_state_dict(state_dict)
    print("模型加载成功！")

    print("欢迎使用AI智评模型！输入 quit 或者 q 退出...")

    # 核心是一个死循环
    while True:
        # 等待用户输入
        user_input_text = input(">")

        # 如果是 quit 或者 q，就退出
        if user_input_text in ['q', 'quit']:
            print("欢迎下次使用！")
            break

        # 如果输入为空字符，继续输入
        if user_input_text.strip() == "":
            print("请输入有效内容...")
            continue

        # 调用预测逻辑，得到预测结果
        result = predict(user_input_text, model=model, tokenizer=tokenizer, device=device)
        # 根据概率判断分类
        if result > 0.5:
            print(f"正向 置信度：{result}")
        else:
            print(f"负向 置信度：{1 - result}")


if __name__ == '__main__':
    run_predict()

