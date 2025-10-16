# -*- coding: utf-8 -*-
"""
# @file name  : resnet-inference.py
# @author     : TingsongYu https://github.com/TingsongYu
# @date       : 2020-06-23
# @brief      : inference demo
"""

import os

os.environ['NLS_LANG'] = 'SIMPLIFIED CHINESE_CHINA.UTF8'
import time
import json
import torch
import torchvision.transforms as transforms
from PIL import Image

# 修复 matplotlib 后端问题 - 在导入 pyplot 之前设置
import matplotlib

try:
    # 尝试使用 TkAgg 后端
    matplotlib.use('TkAgg')
    print("使用 TkAgg 后端")
except:
    try:
        # 备选方案 1: Qt5Agg
        matplotlib.use('Qt5Agg')
        print("使用 Qt5Agg 后端")
    except:
        try:
            # 备选方案 2: 使用 PyCharm 的特殊后端
            matplotlib.use('module://backend_interagg')
            print("使用 PyCharm 后端")
        except:
            # 最终备选: 非交互式后端
            matplotlib.use('Agg')
            print("使用非交互式后端，结果将保存为图片")

from matplotlib import pyplot as plt
from R_resnet.tools.common_tools import get_resnet_18, get_resnet_50

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def img_transform(img_rgb, transform=None):
    """
    将数据转换为模型读取的形式
    :param img_rgb: PIL Image
    :param transform: torchvision.transform
    :return: tensor
    """

    if transform is None:
        raise ValueError("找不到transform！必须有transform对img进行处理")

    img_t = transform(img_rgb)
    return img_t


def process_img(path_img):
    # hard code
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    inference_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    # path --> img
    img_rgb = Image.open(path_img).convert('RGB')

    # img --> tensor
    img_tensor = img_transform(img_rgb, inference_transform)
    img_tensor.unsqueeze_(0)  # chw --> bchw
    img_tensor = img_tensor.to(device)

    return img_tensor, img_rgb


def load_class_names(p_clsnames, p_clsnames_cn):
    """
    加载标签名
    :param p_clsnames:
    :param p_clsnames_cn:
    :return:
    """
    with open(p_clsnames, "r") as f:
        class_names = json.load(f)
    with open(p_clsnames_cn, encoding='UTF-8') as f:  # 设置文件对象
        class_names_cn = f.readlines()
    return class_names, class_names_cn


def save_plot_with_results(img_rgb, pred_str, top5_num, cls_n, save_path='prediction_result.png'):
    """
    保存结果图片，避免显示问题
    """
    plt.figure(figsize=(12, 8))
    plt.imshow(img_rgb)
    plt.title("Predict: {}".format(pred_str), fontsize=16, fontweight='bold')

    # 添加 top5 结果
    text_str = [cls_n[t] for t in top5_num]
    for idx in range(len(top5_num)):
        plt.text(5, 15 + idx * 30, "Top {}: {}".format(idx + 1, text_str[idx]),
                 bbox=dict(fc='yellow', alpha=0.7), fontsize=12)

    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"预测结果已保存为: {save_path}")


if __name__ == "__main__":

    # config
    path_state_dict_18 = os.path.join(BASE_DIR, "..", "data", "resnet18-5c106cde.pth")
    path_state_dict_50 = os.path.join(BASE_DIR, "..", "data", "resnet50-19c8e357.pth")
    path_img = os.path.join(BASE_DIR, "..", "data", "Golden Retriever from baidu.jpg")
    # path_img = os.path.join(BASE_DIR, "..", "data", "tiger cat.jpg")
    path_classnames = os.path.join(BASE_DIR, "..", "data", "imagenet1000.json")
    path_classnames_cn = os.path.join(BASE_DIR, "..", "data", "imagenet_classnames.txt")

    # load class names
    cls_n, cls_n_cn = load_class_names(path_classnames, path_classnames_cn)

    # 1/5 load img
    img_tensor, img_rgb = process_img(path_img)

    # 2/5 load model
    resnet_model = get_resnet_18(path_state_dict_18, device, True)
    # resnet_model = get_resnet_50(path_state_dict_50, device, True)

    # 3/5 inference  tensor --> vector
    with torch.no_grad():
        time_tic = time.time()
        outputs = resnet_model(img_tensor)
        time_toc = time.time()

    # 4/5 index to class names
    _, pred_int = torch.max(outputs.data, 1)
    _, top5_idx = torch.topk(outputs.data, 5, dim=1)

    # 修复 numpy 转换警告
    pred_idx = int(pred_int.cpu().item())  # 使用 .item() 避免警告
    top5_num = top5_idx.cpu().numpy().squeeze()

    pred_str, pred_cn = cls_n[pred_idx], cls_n_cn[pred_idx]
    print("=" * 50)
    print("推理结果:")
    print("图片: {}".format(os.path.basename(path_img)))
    print("预测类别: {}".format(pred_str))
    print("中文类别: {}".format(pred_cn))
    print("耗时: {:.2f}s".format(time_toc - time_tic))
    print("=" * 50)

    # 打印 top5 结果
    print("Top 5 预测:")
    for idx, top_idx in enumerate(top5_num):
        print("Top {}: {} - {}".format(idx + 1, cls_n[top_idx], cls_n_cn[top_idx].strip()))

    # 5/5 可视化 - 使用安全的显示方式
    backend = matplotlib.get_backend()
    print(f"当前 matplotlib 后端: {backend}")

    if backend.lower() == 'agg':
        # 如果是非交互式后端，保存图片
        save_plot_with_results(img_rgb, pred_str, top5_num, cls_n)
    else:
        # 尝试显示图片
        try:
            plt.figure(figsize=(12, 8))
            plt.imshow(img_rgb)
            plt.title("Predict: {}".format(pred_str), fontsize=16, fontweight='bold')

            # 添加 top5 结果
            text_str = [cls_n[t] for t in top5_num]
            for idx in range(len(top5_num)):
                plt.text(5, 15 + idx * 30, "Top {}: {}".format(idx + 1, text_str[idx]),
                         bbox=dict(fc='yellow', alpha=0.7), fontsize=12)

            plt.axis('off')
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"显示图片时出错: {e}")
            print("改为保存图片...")
            save_plot_with_results(img_rgb, pred_str, top5_num, cls_n)