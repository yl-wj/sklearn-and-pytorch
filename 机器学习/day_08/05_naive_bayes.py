"""朴素贝叶斯：GaussianNB 数值分类 + MultinomialNB 中文短信管道。"""
from _common import classification_metrics, lesson_cli, plt, save_csv, save_figure, three_way_split
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline


def run(output):
    wine = load_wine(as_frame=True)
    split = three_way_split(wine.data, wine.target)
    rows, models = [], {}
    for smoothing in [1e-11, 1e-9, 1e-7, 1e-5]:
        model = make_pipeline(SimpleImputer(strategy="median"), GaussianNB(var_smoothing=smoothing))
        model.fit(split.X_train, split.y_train)
        models[smoothing] = model
        rows.append({"var_smoothing": smoothing, **classification_metrics(
            split.y_valid, model.predict(split.X_valid))})
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False, kind="stable")
    smoothing = float(table.iloc[0].var_smoothing)
    winner = models[smoothing]
    prediction = winner.predict(split.X_test)
    save_csv(table, output / "gaussian_validation.csv")
    # 手工编写的格式演示，中文提前用空格分词；不冒充大规模真实短信性能基准。
    train_text = [
        "今晚 一起 吃饭 记得 回复", "会议 改到 明天 上午 请 确认", "快递 已到 驿站 请 领取",
        "周末 一起 运动 吗", "课程 作业 已经 提交", "明天 开会 请 带 电脑",
        "今天 天气 很好 一起 散步", "请 帮我 带 一份 午饭", "爸爸 晚上 回家 吃饭",
        "项目 文件 已经 发到 邮箱 请 查收", "现在 报名 课程 参加 学校 会议", "请 确认 明天 的 工作 安排",
        "免费 领取 大奖 点击 链接", "恭喜 中奖 立即 转账 领取 奖金", "限时 优惠 贷款 无需 抵押",
        "点击 链接 免费 领取 红包", "低息 贷款 立即 申请 到账", "恭喜 您 获得 大奖 请 转账",
        "优惠 秒杀 点击 链接 购买", "免费 抽奖 中奖 奖金 等你 领取", "贷款 优惠 快速 到账",
        "中奖 通知 点击 链接 领取 红包", "限时 返利 立即 转账 购买", "无需 抵押 贷款 立即 申请",
    ]
    train_labels = [0] * 12 + [1] * 12
    examples = ["明天 上午 一起 开会 请 确认", "点击 链接 领取 中奖 奖金",
                "周末 回家 一起 吃饭", "低息 贷款 无需 抵押 立即 到账",
                "免费 课程 明天 在 学校 开始", "项目 文件 请 回复 确认"]
    # 词表由训练短信学习，不能先对训练+新短信 fit_transform。
    text_model = make_pipeline(
        CountVectorizer(tokenizer=str.split, token_pattern=None, ngram_range=(1, 2)),
        MultinomialNB(alpha=1.0),
    )
    text_model.fit(train_text, train_labels)
    positive = list(text_model.classes_).index(1)
    text_scores = text_model.predict_proba(examples)[:, positive]
    text_predictions = text_model.predict(examples)
    demonstration = pd.DataFrame({"text": examples, "predicted_spam": text_predictions, "spam_score": text_scores})
    save_csv(demonstration, output / "sms_format_demo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(split.y_test, prediction, labels=[0, 1, 2],
        display_labels=wine.target_names, cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set(title="GaussianNB：Wine 最终测试集", xlabel="预测", ylabel="真实")
    axes[1].barh([f"示例 {i+1}" for i in range(len(examples))], text_scores, color="#0d9488")
    axes[1].axvline(0.5, color="gray", linestyle="--")
    axes[1].set(title="手工短信格式演示（原文见 CSV）", xlabel="模型垃圾短信分数（未作概率校准）", xlim=(0, 1))
    save_figure(fig, output / "naive_bayes.png")
    return {"lesson": "朴素贝叶斯", "gaussian_var_smoothing": smoothing,
            "test": classification_metrics(split.y_test, prediction),
            "sms_examples": len(examples), "sms_demonstration": demonstration.to_dict(orient="records"),
            "note": "连续特征用 GaussianNB；非负词频用 MultinomialNB。短信为手工演示，不报告泛化准确率。"}


if __name__ == "__main__":
    lesson_cli(run, "05_naive_bayes", "朴素贝叶斯：数值分布、中文词频与短信分类")
