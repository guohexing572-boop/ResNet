import os
from datetime import datetime
import numpy as np
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.optim as optim
from R_resnet.tools.cifar10_dataset import CifarDataset
from R_resnet.tools.resnet import resnet56, resnet20
from R_resnet.tools.common_tools import ModelTrainer, show_confMat, plot_line

# 设置基础路径和设备
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择GPU或CPU

if __name__ == "__main__":
    # ============================ 配置参数 ============================
    # 数据集路径
    train_dir = os.path.join(BASE_DIR, "..", "..", "Data", "cifar-10", "cifar10_train")
    test_dir = os.path.join(BASE_DIR, "..", "..", "Data", "cifar-10", "cifar10_test")

    # 创建日志目录，以当前时间命名
    now_time = datetime.now()
    time_str = datetime.strftime(now_time, '%m-%d_%H-%M')
    log_dir = os.path.join(BASE_DIR, "..", "results", time_str)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # CIFAR-10数据集的10个类别
    class_names = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    num_classes = 10

    # 训练超参数
    MAX_EPOCH = 182  # 总训练轮数，基于64000次迭代计算得出
    BATCH_SIZE = 128  # 批大小
    LR = 0.1  # 初始学习率
    log_interval = 1  # 日志记录间隔
    val_interval = 1  # 验证间隔
    start_epoch = -1  # 起始epoch（用于断点续训）
    milestones = [92, 136]  # 学习率调整的里程碑epoch（在32k和48k迭代时学习率除以10）这是论文说的，计算得到92,136

    # ============================ step 1/5 数据加载 ============================
    # 图像归一化参数（ImageNet统计值）
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    # 训练数据变换：包含数据增强
    train_transform = transforms.Compose([
        transforms.Resize(32),  # 调整大小到32x32
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转（概率0.5）
        transforms.RandomCrop(32, padding=4),  # 随机裁剪（带4像素填充）
        transforms.ToTensor(),  # 转换为Tensor
        transforms.Normalize(norm_mean, norm_std),  # 归一化
    ])

    # 验证数据变换：不包含数据增强
    valid_transform = transforms.Compose([
        transforms.Resize((32, 32)),  # 调整大小到32x32
        transforms.ToTensor(),  # 转换为Tensor
        transforms.Normalize(norm_mean, norm_std),  # 归一化
    ])

    # 创建数据集实例
    train_data = CifarDataset(data_dir=train_dir, transform=train_transform)
    valid_data = CifarDataset(data_dir=test_dir, transform=valid_transform)

    # 创建数据加载器
    train_loader = DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    valid_loader = DataLoader(dataset=valid_data, batch_size=BATCH_SIZE, num_workers=2)

    # ============================ step 2/5 模型定义 ============================
    resnet_model = resnet20()  # 使用ResNet-20模型
    resnet_model.to(device)  # 将模型移动到设备（GPU/CPU）

    # ============================ step 3/5 损失函数 ============================
    criterion = nn.CrossEntropyLoss()  # 交叉熵损失函数，适用于多分类任务

    # ============================ step 4/5 优化器 ============================
    # 使用SGD优化器，带动量和权重衰减
    optimizer = optim.SGD(resnet_model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)

    # 学习率调度器：在指定epoch处将学习率乘以0.1
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, gamma=0.1, milestones=milestones)

    # ============================ step 5/5 训练循环 ============================
    # 记录训练过程中的损失和准确率
    loss_rec = {"train": [], "valid": []}
    acc_rec = {"train": [], "valid": []}
    best_acc, best_epoch = 0, 0  # 记录最佳准确率和对应的epoch

    # 开始训练循环
    for epoch in range(start_epoch + 1, MAX_EPOCH):
        # 训练一个epoch
        loss_train, acc_train, mat_train = ModelTrainer.train(train_loader, resnet_model, criterion, optimizer, epoch,
                                                              device, MAX_EPOCH)
        # 验证一个epoch
        loss_valid, acc_valid, mat_valid = ModelTrainer.valid(valid_loader, resnet_model, criterion, device)

        # 打印训练信息
        print(
            "Epoch[{:0>3}/{:0>3}] Train Acc: {:.2%} Valid Acc:{:.2%} Train loss:{:.4f} Valid loss:{:.4f} LR:{}".format(
                epoch + 1, MAX_EPOCH, acc_train, acc_valid, loss_train, loss_valid, optimizer.param_groups[0]["lr"]))

        scheduler.step()  # 更新学习率

        # 记录损失和准确率
        loss_rec["train"].append(loss_train), loss_rec["valid"].append(loss_valid)
        acc_rec["train"].append(acc_train), acc_rec["valid"].append(acc_valid)

        # 绘制并保存混淆矩阵
        show_confMat(mat_train, class_names, "train", log_dir, verbose=epoch == MAX_EPOCH - 1)
        show_confMat(mat_valid, class_names, "valid", log_dir, verbose=epoch == MAX_EPOCH - 1)

        # 绘制损失和准确率曲线
        plt_x = np.arange(1, epoch + 2)
        plot_line(plt_x, loss_rec["train"], plt_x, loss_rec["valid"], mode="loss", out_dir=log_dir)
        plot_line(plt_x, acc_rec["train"], plt_x, acc_rec["valid"], mode="acc", out_dir=log_dir)

        # 保存最佳模型（在后半程训练中）
        if epoch > (MAX_EPOCH / 2) and best_acc < acc_valid:
            best_acc = acc_valid
            best_epoch = epoch

            # 创建检查点字典
            checkpoint = {
                "model_state_dict": resnet_model.state_dict(),  # 模型参数
                "optimizer_state_dict": optimizer.state_dict(),  # 优化器状态
                "epoch": epoch,  # 当前epoch
                "best_acc": best_acc  # 最佳准确率
            }

            # 保存检查点
            path_checkpoint = os.path.join(log_dir, "checkpoint_best.pkl")
            torch.save(checkpoint, path_checkpoint)

    # 训练结束，输出最终信息
    print(" done ~~~~ {}, best acc: {} in :{} epochs. ".format(datetime.strftime(datetime.now(), '%m-%d_%H-%M'),
                                                               best_acc, best_epoch))
    now_time = datetime.now()
    time_str = datetime.strftime(now_time, '%m-%d_%H-%M')
    print(time_str)





