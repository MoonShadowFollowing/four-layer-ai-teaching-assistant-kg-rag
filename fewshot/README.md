# 小样本视觉学习 第四阶段

承接上阶段学习路径与搜索项目，在课程知识图谱中增加视觉学习分支。新实验研究知识图谱以外的感知层：用少量标注图片进行分类。旧风险与搜索结果不作图像分类准确率使用。

## 当前交付状态

已实现轻量ResNet12、全二阶MAML、训练集参考均值方差校准、支持集原型自适应、交叉熵加特征分布对齐损失、1-shot与5-shot配对评测、验证集选择校准参数和TorchScript特征骨干导出。GroupNorm用于避免支持集与查询集共享BatchNorm统计，通道较窄，不能与论文常见ResNet12配置直接比较。

本机PyTorch为CPU版本。虽检测到RTX4060，当前环境无法用CUDA。2026年11月29日已完成mini-ImageNet数据接入与校验：64/16/20类，每类600张，类别互斥。已分别以纯交叉熵、交叉熵加对齐正则训练300步，每种shot评测50个配对episode。真实结果见“真实数据初步实验.txt”及“真实实验汇总.json”。训练尚未充分收敛，没有完成真实端侧部署。

复现本次受限预算实验：`python real_upgrade.py --steps 300 --episodes 50`。数据和模型权重保留在本机，不进入小于5MB的提交压缩包。压缩包内可直接浏览合成机制演示和真实结果记录，重新训练需先准备数据及PyTorch环境。

## 快速测试

依赖Python、torch、numpy、Pillow。当前机器已具备这些依赖。

```
python experiment.py --smoke
python extend_previous.py
```

smoke模式用随机张量跑通训练、内循环、评测、参数选择和导出。输出experiment.json明确标注SYNTHETIC_SMOKE_NOT_MINI_IMAGENET。随机准确率不作为模型优劣证据。

## 正式数据

现已加入prepare_data.py，可从learn2learn采用的Zenodo记录7978538下载三个文件，校验公开MD5后用受限反序列化读取，转为84×84 PNG。它会检查64/16/20类、每类600图及跨划分类别互斥。下载总量约1.8GB，转换后另占磁盘空间。失败时可重跑以尝试续传。双击准备数据并验证.bat会顺序下载、验证、执行仅2步的真实数据试跑；试跑用于确认数据接入，不是最终精度。

请将合法取得的mini-ImageNet整理为data/train/类别ID/图片、data/val/类别ID/图片、data/test/类别ID/图片。类别ID必须跨划分互斥；应另核对采用的经典64/16/20划分、图片数量与数据来源。程序不会自动下载或冒充真实数据。

```
python experiment.py --data data --steps 5000 --episodes 600 --out real_results
python experiment.py --data data --steps 5000 --episodes 600 --align-weight 0 --out zero_alignment
```

5000步只是初始预算，需要用验证集学习曲线判断是否充分收敛，不能等同论文复现协议。当前MAML训练为1-shot任务，5-shot结果属于跨shot评测；正式复现需进一步增加匹配shot的元训练。所有方法使用固定配对episode，参数只用验证集选择。置信区间为episode准确率的正态近似，不代表多训练种子的方差。

## 消融口径

同一已训练骨干上提供线性头、普通原型、仅统计校准、仅原型更新、两者联合。训练损失中对齐项的消融必须另外运行align-weight=0，而不能把同一已训练骨干的输出改名为零正则。支持集原型更新为归纳式，不使用查询标签或查询统计；1-shot每类仅一个样本时更新恒等，预计没有独立收益。

## 部署与承接

导出文件只包含特征骨干，正式端侧还需实现同样的图像归一化、支持集校准和分类头，并测量端设备延迟、内存与精度。不能把CPU导出成功写成完成移动端部署。

knowledge_extended.json保留旧10节点并新增7节点。continuity_manifest.json记录原文件哈希。该扩展目前为可导入数据，并未自动改写旧前端。下一步可将真实视觉实验结果链接到相应课程节点，仍保留原BFS/A*/MCTS功能。

## 参考依据

MAML原论文：https://proceedings.mlr.press/v70/finn17a.html

分布校准论文与作者代码：https://openreview.net/forum?id=JWOiYxMG92s 以及 https://github.com/ShuoYang-1998/Few_Shot_Distribution_Calibration

本代码的支持集收缩统计和原型更新属于课程探索方案，不等同该分布校准论文的完整复现，也不能声称为首次提出。
