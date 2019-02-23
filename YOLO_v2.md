&emsp;&emsp;论文：YOLO9000: Better,Faster,Stronger<br>
&emsp;&emsp;地址：https://arxiv.org/pdf/1612.08242.pdf<br>
&emsp;&emsp;项目地址：https://pjreddie.com/darknet/yolo<br>
&emsp;&emsp;GitHub：https://github.com/leeyoshinari/YOLO_v2<br>
***
&emsp;&emsp;YOLO9000是CVPR2017的最佳论文提名。<br>

&emsp;&emsp;YOLO v2是YOLO的升级版，YOLO9000在YOLO v2的基础上对数据集做了融合，使得模型可以检测超过9000种物体；Darknet-19是YOLO v2的一个基础网络模型，它比YOLO v2更快。<br>
&emsp;&emsp;最初写这个项目的原因是因为，在github上搜索yolo v2，没有一个用tensorflow较好实现yolo v2的项目，而官网给出的是非tensorflow代码，且看着不是很舒服（强迫症患者看着很不爽），于是乎，断断续续花了个把月的时间，完成了用tensorflow实现yolo v2，可以随心所欲的训练自己的数据集。关于yolo v2论文的介绍网上已经有很多了，这里话不多说，直接上github。<br>
***
&emsp;&emsp;本项目中，输入图像大小为416×416，输出feature map大小为13×13，每个cell预测5个bounding boxes。<br>

&emsp;&emsp;**1、训练**<br>

&emsp;&emsp;***数据预处理***<br>
&emsp;&emsp;在pascal_voc.py文件中，以VOC2007数据集为例，讲解数据预处理实现过程。<br>

&emsp;&emsp;（1）将训练集和测试集中的所有图片的路径和label分别加载进内存；其中label是经过处理后的结果。<br>

&emsp;&emsp;程序第68行：将目标框进行归一化，其中宽和高是开方后的结果，为什么开方，yolo v1中有提到过“Sum-squared error also equally weights errors in large boxes and small boxes. Our error metric should reflect that small deviations in large boxes matter less than in small boxes. To partially address this we predict the square root of the bounding box width and height instead of the width and height directly.”，这里沿用。<br>
&emsp;&emsp;程序第69-72行：计算目标框的中心点对应到13×13的feature map中具体哪一个cell，也就是说，这个cell负责预测该目标。<br>

&emsp;&emsp;（2）在训练过程中，按批次读入数据进行训练，在next_batches函数中，每迭代一次读入batch_size数量的数据训练，当所有数据读完一遍后，迭代代数加1，并打乱顺序，接着读取数据。在该函数中，图像被读入进来后，resize成416×416的大小，并归一化到[-1, 1]。<br>
 
&emsp;&emsp;***建立模型***<br>
&emsp;&emsp;在yolo_v2.py文件中，建立了yolo v2神经网络模型。yolo v2有23个卷积层，5个池化层，采用了batch_normalize正则，leaky ReLU激活函数。<br>

&emsp;&emsp;在darknet19.py文件中，建立了darknet-19神经网络模型。该模型有19个卷积层，5个池化层，同样也采用了batch_normalize正则，leaky ReLU激活函数。<br>
 
&emsp;&emsp;***计算loss***<br>
&emsp;&emsp;首先要知道神经网络最后一层输出特征图的大小，以VOC数据集为例，假设batch_size为32，则输出大小为32×13×13×5×(4+1+20)，从中分别提取出框的坐标、框的概率和每个类的概率。<br>

&emsp;&emsp;程序第126-129行：按照论文中的计算方式（如下图）进行计算，得到框的坐标。<br>
&emsp;&emsp;程序第138行：计算boxes的预测值和真实值的IOU。<br>
&emsp;&emsp;程序第139行：找出5个boundingboxes中，哪一个和真实的框重合度最高。<br>
&emsp;&emsp;程序第140行：找出所有预测boxes的cell的位置。<br>
&emsp;&emsp;程序第142-148行：分别计算loss（框、框的概率和类的概率）。<br>
&emsp;&emsp;程序第151行：计算平均loss。<br>
 
&emsp;&emsp;***训练***<br>
&emsp;&emsp;在train_val.py文件中，首先需要指定需要恢复的权重文件（如果需要）和显卡号，如果没有GPU，则会使用CPU。<br>

&emsp;&emsp;程序第30行：获取程序中所有变量，用于保存或恢复。<br>
&emsp;&emsp;程序第36-38行：指定学习速率随步长变化，可指数形式变化，也可阶梯状变化。<br>
&emsp;&emsp;程序第39行：采用梯度下降算法最小化loss。<br>
&emsp;&emsp;程序第41行：采用指数滑动平均控制模型中变量的更新速度。<br>
&emsp;&emsp;程序第42-43行：指定依赖关系。<br>
&emsp;&emsp;程序第45行：指定使用哪个GPU。<br>
&emsp;&emsp;程序第47行：初始化所有变量。<br>
&emsp;&emsp;程序第50行：恢复权重（可选）。<br>
&emsp;&emsp;程序第51行：保存成graph，在tensorboard中可视化。<br>
&emsp;&emsp;程序第54-55行：分别读入训练集和测试集数据。<br>
&emsp;&emsp;程序第61行：读入一批batch_size大小的数据。<br>
&emsp;&emsp;程序第66、86、91行：训练。<br>
&emsp;&emsp;程序第88行：将数据保存成graph，在tensorboard中可视化。<br>
&emsp;&emsp;程序第94行：保存权重文件。<br>
 
&emsp;&emsp;在config.py文件中修改最大迭代步数和初始学习速率。<br>
 
----------------------------------------------------------------
&emsp;&emsp;**2、测试**<br>

&emsp;&emsp;在test_val.py文件中，<br>
&emsp;&emsp;程序第32-33行：恢复权重文件。<br>
&emsp;&emsp;程序第183-190行：选择是检测视频中的目标还是检测图片中的目标。<br>
&emsp;&emsp;程序第36-40行：图像预处理。<br>
&emsp;&emsp;程序第42行：将图像输入神经网络，得到预测结果。<br>
&emsp;&emsp;程序第60-62行：采用sigmoid函数归一化框的概率。<br>
&emsp;&emsp;程序第64-65行：采用softmax函数归一化类的概率。<br>
&emsp;&emsp;程序第67行：计算预测目标的置信度。<br>
&emsp;&emsp;程序第69行：找出所有大于阈值的置信度，如果大于，则该位置置1。<br>
&emsp;&emsp;程序第70行：返回非0元素的下标，也就是说，把检测结果中所有大于阈值的结果全部找出来。<br>
&emsp;&emsp;程序第71-73行：分别取出置信度大于阈值对应的框的坐标、置信度和类别。<br>
&emsp;&emsp;程序第75行：将置信度从大到小排序，返回排序后的下标。<br>
&emsp;&emsp;程序第76-78行：框的坐标、置信度和类分别排序。<br>
&emsp;&emsp;程序第80-85行：非极大值抑制。<br>
&emsp;&emsp;程序第87-90行：得到非极大值抑制后的结果，也就是最终的结果。<br>
&emsp;&emsp;程序第46-50行：将计算得到的坐标缩放至原图比例。<br>
&emsp;&emsp;程序第132-140行：将结果写到图像上，并显示。<br>

&emsp;&emsp;最后，放一个效果图<br>
![](https://github.com/leeyoshinari/YOLO_v2/blob/master/test/yolo%20v2%20demo.gif)

