import jieba
import torch
from model import InputMethodRNNLM
from config import *
from tokenizer import JiebaTokenizer

# 预测核心逻辑：模型前向传播
def predict_topk(model, inputs, k=5):
    model.eval()
    with torch.no_grad():
        # 前向传播，得到输出形状 (N, vocab_size)
        outputs = model(inputs)
    # 直接取输出中的topk
    top_ids = torch.topk(outputs, k).indices.tolist()
    return top_ids

# 预测函数：传入一串文本，得到接下来最可能的5个词
def predict(text, k, model, tokenizer, device):

    # 1. 处理文本，得到模型输入
    # 1.1 分词、id化
    ids = tokenizer.encode(text)
    # 1.2 转换为Tensor
    inputs = torch.tensor([ids]).to(device)

    # 2. 调用核心预测逻辑
    top_ids = predict_topk(model, inputs, k=k)

    # 3. 将id转成token
    top_tokens = [ tokenizer.id2word[id] for id in top_ids[0] ]

    return top_tokens

# 调用预测逻辑的应用程序
def run_predict():
    # 1. 定义设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 创建分词器
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR/VOCAB_FILE)
    print("词表加载成功！")

    # 3. 加载模型
    model = InputMethodRNNLM(vocab_size=tokenizer.vocab_size).to(device)
    state_dict = torch.load(MODELS_DIR/BEST_MODEL)
    model.load_state_dict(state_dict)
    print("模型加载成功！")

    print("欢迎使用智能输入法模型！输入 quit 或者 q 退出...")

    # 保存用户输入历史
    input_history = ""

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

        # 添加到历史输入文本中
        input_history += user_input_text
        print("输入历史文本：", input_history)

        # 调用预测逻辑，得到预测结果
        top5_tokens = predict(input_history, k=5, model=model, tokenizer=tokenizer, device=device)
        print("预测结果：", top5_tokens)


if __name__ == '__main__':
    # vocab_size = 1000
    # # 输入数据
    # inputs = torch.randint(0, vocab_size, (2, 5))
    #
    # # 模型
    # model = InputMethodRNNLM(vocab_size=vocab_size)
    #
    # # 预测topk id
    # top5_ids = predict_topk(model, inputs)
    # print(top5_ids)

    # top5_tokens = predict("我们公司开发", k=5)
    # print(top5_tokens)

    run_predict()

