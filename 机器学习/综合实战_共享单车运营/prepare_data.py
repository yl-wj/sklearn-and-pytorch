"""获取并核验数据。已有缓存时默认不联网、不改写原始数据。"""

from hashlib import sha256
import json
import pandas as pd

from common import configure_output, ensure_data, parser_for, temporal_split


def main():
    """准备原始 CSV，核对来源哈希，再打印四段数据的时间范围。"""
    configure_output()
    args = parser_for("下载/检查 UCI 共享单车小时数据").parse_args()

    # 本地已有文件时直接使用；离线模式下缺失数据会明确报错。
    path = ensure_data(args.data_path, args.offline)

    # source.json 记录原始 CSV 的 SHA256，用于发现缓存被编辑或损坏的情况。
    source = path.parent / "source.json"
    if source.is_file():
        expected = json.loads(source.read_text(encoding="utf-8"))["sha256"]
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("缓存 SHA256 与来源记录不符，请确认是否修改过原始 CSV。")

    # 与所有训练章节共用同一切分函数，先确认样本量和时间边界再开始建模。
    dataset = temporal_split(pd.read_csv(path))

    print(f"原始数据：{len(dataset.raw):,} 行，{path}")
    for name, part in dataset.parts.items():
        print(
            f"{name:12}: {len(part.y):5,} 行，{part.raw.timestamp.min()} 至 {part.raw.timestamp.max()}"
        )

    print(
        f"高峰定义：训练集需求的 75% 分位数，cnt >= {dataset.high_cutoff:g} 次/小时。"
    )


if __name__ == "__main__":
    main()
