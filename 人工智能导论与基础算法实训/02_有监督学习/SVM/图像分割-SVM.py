import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from skimage import io

pic = io.imread(r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\支持向量机\littleduck.jpg")
# 查看矩阵pic的大小和类型
print('pic的大小：{}，类型：{}'.format(pic.shape, type(pic)))

plt.figure(1)
plt.imshow(pic)
plt.show()

# 背景（湖水）训练样本 10*3
TrainData_background = np.array(
    [[52, 74, 87], [76, 117, 150], [19, 48, 62], [35, 64, 82], [46, 58, 36], [50, 57, 23], [110, 127, 135],
     [156, 173, 189], [246, 242, 232], [166, 174, 151]])

# 前景（鸭子）训练样本 8*3
TrainData_foreground = np.array(
    [[211, 192, 107], [202, 193, 164], [32, 25, 0], [213, 201, 151], [115, 75, 16], [101, 70, 0], [169, 131, 22],
     [150, 133, 87]])

# let background be 0 & foreground 1
# 即 属于背景（湖水）的点为0，属于前景（鸭子）的点位1
TrainLabel = np.append(np.zeros(len(TrainData_background)), np.ones(len(TrainData_foreground)), axis=0)
TrainData = np.append(TrainData_background, TrainData_foreground, axis=0)

model = SVC(kernel='linear')
model.fit(TrainData, TrainLabel)

TrainPredict = model.predict(TrainData)
print('训练集准确率；{}'.format(accuracy_score(TrainLabel, TrainPredict)))
# 求三维矩阵pic的行数m，列数n，页数k
m, n, k = pic.shape
# 将三维矩阵pic转成m*n行，k列的双精度二维矩阵
TestData = np.reshape(pic, (m * n, k))
# 查看矩阵TestData的大小和类型
print('TestData的大小：{}，类型：{}'.format(TestData.shape, type(TestData)))
# 预测前景（鸭子）和背景（湖水）的标签
TestPredict = model.predict(TestData)

# 根据预测得到的前景（鸭子）和背景（湖水）标签对整个图像的像素点进行分类，进而达到图像分割目的。
ind = np.reshape(np.tile(np.expand_dims(TestPredict, axis=1), (1, 3)), (m, n, k))
# ind = logical(ind);
pic_seg = np.copy(pic)
pic_seg[ind == 0] = 0

# 展示分割后的图像
plt.figure(1)
plt.imshow(pic_seg)
plt.show()
# 分割前和分割后图像对比查看
plt.figure(2)
plt.subplot(1, 2, 1)
plt.imshow(pic)
plt.subplot(1, 2, 2)
plt.imshow(pic_seg)
plt.show()
