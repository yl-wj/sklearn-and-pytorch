# 数据来源与输入口径

缓存文件 `hour.csv` 是从 UCI 官方 ZIP 提取的原始字节，没有添加模拟标签或修改数值。共 17,379 行；原始说明保存在 `Readme_original.txt`。`source.json` 记录来源、下载时间和 SHA256，运行 `python prepare_data.py --offline` 可核验。

- 数据集：[Bike Sharing，UCI dataset 275](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)。
- 作者：Hadi Fanaee-T。数据 DOI：[10.24432/C5W894](https://doi.org/10.24432/C5W894)。
- UCI 当前许可：[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 原始研究引用：Fanaee-T, Hadi, and João Gama. *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence (2013). [DOI: 10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3)。
- 下载地址：[UCI 原始 ZIP](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip)。

预测输入需要 `dteday, hr, holiday, weathersit, temp, atemp, hum, windspeed` 八列。日期为数据源所在地的本地日期、小时为 0～23；假日标记需符合该数据源的日历。周几、工作日、月份等由代码重新计算。

四列天气数值沿用原始 CSV 的归一化尺度，合法范围在本项目中检查为 0～1，不接受直接填入的摄氏温度、湿度百分数或原始风速。原 ZIP 说明与 UCI 当前页面对部分温度归一化描述存在差异，本例不进行物理单位反转换；接入新的天气源时应先确认并统一尺度，然后重新验证。示例仅演示历史数据接口。

本数据不含站点库存、归还事件或完整的未满足需求，原始记录缺失的小时也不直接视为零需求。导出结果由项目另存到 `outputs/`，不会覆盖此原始数据。
