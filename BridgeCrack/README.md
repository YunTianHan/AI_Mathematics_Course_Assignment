# 混凝土表面裂缝区域分割

## 项目作者：周力鹏 学号：202616131386 （个人完成）

## 运行入口

在 PyCharm 打开 BridgeCrack，使用原有的 pytorch 环境。项目和桥梁裂缝数据集放在同一层目录。若使用其他位置，将 CRACK_DATA 设为含 train、valid、test 的目录。

- dataset.py 可独立运行，检查图像与标签配对、按文件名前缀检查增强副本，生成缓存、清单及 50 个训练样本的标注预览。
- Smoke Test 对应 python train.py --smoke。每组用 16 张训练图和 8 张验证图检查梯度更新、保存与加载，输出在 outputs/smoke。试跑指标不用于报告。
- Train A-F 对应 python train.py。启动后顺序训练六组，已有检查点时自动恢复，跳过完成的组。运行时会自动完成数据处理。
- 同一项目只允许一个训练进程。在 outputs/formal 下创建无扩展名的空文件 PAUSE 可在一轮结束时暂停。恢复时移走 PAUSE 后重新运行正式配置。直接停止会丢失当前未完成的一轮。

## 设计和数据

数据来自 Roboflow 上的 Cracks Yolo Nas v3（CC BY 4.0），原始链接 https://universe.roboflow.com/crackdataannotations/cracks-yolo-nas/dataset/3 。保留原始划分和已有增强，仅使用全为多边形标注的训练 2385 张、验证 230 张、测试 120 张。

|组|跳跃连接|损失函数|
|---|---|---|
|A|直接连接|BCE|
|B|直接连接|Dice|
|C|直接连接|两项等权|
|D|通道注意力|两项等权|
|E|空间注意力|两项等权|
|F|CBAM|两项等权|

每组使用 384×384 RGB 输入、32 起始通道、AdamW、学习率 0.001、权重衰减 0.0001、批量 8、种子 42。每组最多 50 轮，验证 Dice 连续 10 轮无提升则早停。按验证 Dice 选择最佳模型，使用固定阈值 0.5，在全体像素上统计前景指标。

## 查看结果

在 outputs/formal 查看 progress.log。A 至 F 子目录包含每轮 history.csv、最优权重 best.pt、断点 last.pt。各组完成后增加测试结果 metrics.json 和同一批测试样本的 examples.png，依次为原图、区域标注、输出概率和预测结果。summary.csv、comparison.png 随每组完成更新。只有出现 ALL SIX COMPLETE 且汇总表含 A 至 F 六行时，六组才全部结束。

比较 A/B/C 的损失设计和 C/D/E/F 的注意力结构。记录对照实验的真实表现，即使改进未提升也保留。方法参考 Ronneberger 等（2015）U-Net 和 Woo 等（2018）CBAM。

## 本机已验证的主要依赖

Python 3.11.16、PyTorch 2.13.0+cu126、NumPy 2.4.6、OpenCV 4.10.0、Matplotlib 3.11.2。项目仅在本进程设置单线程 MKL 以避免 OpenMP 库冲突。代码包不包含图片、缓存、权重及实验结果。