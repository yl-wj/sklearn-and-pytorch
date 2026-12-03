from tkinter import Tk, Canvas, YES, BOTH, NW
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from skimage import io
import cv2

image_path = r"E:\课程学习\人工智能导论与基础算法实训\data\有监督学习\支持向量机\littleduck.jpg"


class Func:
    def __init__(self, canvas, image_array):
        self.TrainData_background = []
        self.TrainData_foreground = []
        self.canvas = canvas
        self.img_h, self.img_w, self.img_c = image_array.shape
        self.image_array = image_array

    def background_func(self, event):
        if event.x >= self.img_w:
            event.x = self.img_w - 1
        if event.y >= self.img_h:
            event.y = self.img_h - 1
        self.TrainData_foreground += [self.image_array[event.y, event.x]]
        self.canvas.create_line(event.x, event.y - 1, event.x, event.y + 1, fill='blue')

    def foreground_func(self, event):
        if event.x >= self.img_w:
            event.x = self.img_w - 1
        if event.y >= self.img_h:
            event.y = self.img_h - 1
        self.TrainData_background += [self.image_array[event.y, event.x]]
        self.canvas.create_line(event.x - 1, event.y, event.x + 1, event.y, fill='red')


def get_rgb():
    root = Tk(className='鼠标左键选择前景点，鼠标右键选择背景点, 退出请关闭')
    im1 = Image.open(image_path)
    im2 = ImageTk.PhotoImage(im1)
    image_array = np.array(im1)
    img_h, img_w, img_c = image_array.shape

    canvas = Canvas(root, width=img_w, height=img_h)
    canvas.pack(expand=YES, fill=BOTH)
    func = Func(canvas, image_array)
    canvas.bind("<Button-1>", func.background_func)
    canvas.bind("<Button-3>", func.foreground_func)
    canvas.pack()
    canvas.create_image(0, 0, anchor=NW, image=im2)
    root.mainloop()
    return np.array(func.TrainData_background, dtype=np.float32), np.array(func.TrainData_foreground, dtype=np.float32)


# 背景训练样本         前景训练样本
TrainData_background, TrainData_foreground = get_rgb()
if len(TrainData_foreground) == 0:
    print('没有选择前景点')
elif len(TrainData_background) == 0:
    print('没有选择背景点')
else:
    pic = io.imread(image_path)
    # 查看矩阵pic的大小和类型
    print('pic的大小：{}，类型：{}'.format(pic.shape, type(pic)))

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
    ind = np.reshape(np.tile(np.expand_dims(TestPredict, axis=1), (1, k)), (m, n, k))
    pic_seg = np.copy(pic)
    pic_seg[ind == 0] = 0

    # 分割前和分割后图像对比查看
    pic = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)
    pic_seg = cv2.cvtColor(pic_seg, cv2.COLOR_BGR2RGB)
    cv2.imshow("Original image", pic)
    cv2.imshow("Segmentation image", pic_seg)
    cv2.waitKey()
    cv2.destroyAllWindows()

