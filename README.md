如何通过训练yolo柑橘橘子成熟度检测数据集 通过训练出的权重建立 基于深度学习YOLOv5的橘子成熟度检测系统
@[toc]

柑橘橘子成熟度检测数据集
3类，7200张图像（果园实拍图/单个果实图），3GB，YOlO格式标注：
'green orange', 不成熟
'half-green orange', 半成熟
'orange' 成熟![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e18ea8fdbe974bf7854b9f821e3bcfc9.png)


构建一个基于YOLOv5的橘子成熟度检测系统，涉及数据准备、模型训练、使用训练好的权重进行推理以及将该系统集成到实际应用中。

代码示例：仅供参考，

### 1. 数据准备

假设你的数据集已经按照YOLO格式标注，并且分为训练集和验证集。首先确保每个图像都有相应的标注文件（通常是`.txt`格式），这些文件应该位于与图像对应的目录下，且命名应与图像文件名相同（除了扩展名不同）。每行代表一个对象，格式为`<class_index> <x_center> <y_center> <width> <height>`，其中坐标值归一化到0-1之间。

### 2. 配置数据集

创建一个名为`data_orange_maturity.yaml`的文件，用于定义数据集路径和类别信息：

```yaml
train: path/to/train/images
val: path/to/valid/images

nc: 3  # 类别数量
names: ['green orange', 'half-green orange', 'orange']
```

请根据实际情况替换`path/to/train/images`和`path/to/valid/images`为你自己的路径。

### 3. 环境搭建

确保安装了必要的库和工具：

```bash
pip install torch torchvision torchaudio
git clone https://github.com/ultralytics/yolov5  # 克隆YOLOv5仓库
cd yolov5
pip install -r requirements.txt
```

### 4. 模型训练

使用YOLOv5的训练脚本来训练模型。在`yolov5`目录下运行以下命令：

```bash
python train.py --img 640 --batch 16 --epochs 100 --data data_orange_maturity.yaml --weights yolov5s.pt
```

- `--img`: 输入图像尺寸（例如640）。
- `--batch`: 批次大小（例如16）。
- `--epochs`: 训练周期数（例如100）。
- `--data`: 数据配置文件路径（即`data_orange_maturity.yaml`）。
- `--weights`: 预训练权重路径（可以使用YOLOv5的预训练模型作为起点，如`yolov5s.pt`）。

### 5. 使用训练好的权重进行推理

#### 单张图片推理

可以使用以下命令对单张图片进行预测：

```bash
python detect.py --source path/to/image.jpg --weights runs/train/exp/weights/best.pt --conf 0.25
```

#### 批量推理

如果想要对一个目录中的所有图像进行批量推理，只需指定目录路径作为`--source`参数的值：

```bash
python detect.py --source path/to/images_folder --weights runs/train/exp/weights/best.pt --conf 0.25
```

### 6. 将系统集成到应用程序中

为了将这个系统集成到更大的应用程序中，你可以直接调用YOLOv5的Python API来执行推理。这里是一个简单的示例代码片段，演示如何加载模型并对图像进行推理：

```python
import torch

# 加载模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/exp/weights/best.pt')  # 或者直接使用路径加载

# 图像路径
img_path = 'path/to/image.jpg'

# 推理
results = model(img_path)

# 显示结果
results.print()  # 控制台输出
results.show()   # 显示标注后的图像
results.save()   # 保存标注后的图像到'runs/detect/exp'目录下
```

### 7. 性能评估

在部署前，建议对模型进行全面的性能评估，包括但不限于mAP、召回率、精确率等指标。这可以通过运行`val.py`脚本完成：

```bash
python val.py --data data_orange_maturity.yaml --weights runs/train/exp/weights/best.pt --img 640
```

### 8. 系统优化与部署

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/24efbc597e174c8cbdc029166341490e.png)


```bash
# 导出为ONNX格式
python export.py --weights runs/train/exp/weights/best.pt --include onnx
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/35bd1057e395441b81ff097545e13374.png)

基于深度学习YOLOv5的橘子成熟度检测系统。
以下文字及代码仅供参考。
