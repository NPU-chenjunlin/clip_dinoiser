import os
import sys
import random
from typing import List

# 添加项目根目录到路径，以便导入其他模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from operator import itemgetter
import torch.nn.functional as F
import torchvision.transforms as T
from hydra import compose, initialize

from models.builder import build_model
from helpers.visualization import mask2rgb
from segmentation.datasets.pascal_context import PascalContextDataset

# 配置常量
DATASET_NAME = "voc"
NUM_SAMPLES = 5  # 默认处理的样本数量
OUTPUT_DIR = "./results/voc"  # 固定输出目录
CHECKPOINT_PATH = "./checkpoints/last.pt"  # 检查点路径
CONFIG_NAME = "clip_dinoiser.yaml"  # 配置文件名
DEFAULT_PROMPTS = ["background", "person", "animal", "vehicle", "object", "plant"]  # 默认提示词

# 初始化配置
initialize(config_path="../configs", version_base=None)
PALETTE = list(PascalContextDataset.PALETTE)

def visualize_per_image(file_path: str, TEXT_PROMPTS: List[str], model: torch.nn.Module, device: str, output_dir: str):
    """
    可视化分割结果并将其与标签一起保存到输出目录中。
    
    Args:
        file_path: [str] 图像文件路径
        TEXT_PROMPTS: [list(str)] 用于分割的文本提示列表
        model: [torch.nn.module] 用于推理的加载模型
        device: "cpu" 或 "cuda"
        output_dir: [str] 输出目录
    """
    assert os.path.isfile(file_path), f"文件不存在: {file_path}"
    
    # 获取图像名称（不带路径和扩展名）
    img_name = os.path.basename(file_path).split('.')[0]
    
    # 加载并转换图像
    img = Image.open(file_path).convert('RGB')
    img_tens = T.PILToTensor()(img).unsqueeze(0).to(device) / 255.

    h, w = img_tens.shape[-2:]
    
    # 使用模型进行推理
    output = model(img_tens).cpu()
    output = F.interpolate(output, scale_factor=model.vit_patch_size, mode="bilinear",
                           align_corners=False)[..., :h, :w]
    output = output[0].argmax(dim=0)
    mask = mask2rgb(output, PALETTE)
    
    # 保存分割结果
    fig = plt.figure()
    plt.imshow(mask)
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{img_name}_ours.png'), bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    # 保存标签
    fig = plt.figure()
    classes = np.unique(output).tolist()
    plt.imshow(np.array(itemgetter(*classes)(PALETTE)).reshape(1, -1, 3))
    plt.xticks(np.arange(len(classes)), list(itemgetter(*classes)(TEXT_PROMPTS)), rotation=45)
    plt.yticks([])
    plt.savefig(os.path.join(output_dir, f'{img_name}_labels.png'), bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    # 保存原始图像作为参考
    fig = plt.figure()
    plt.imshow(img)
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{img_name}_original.png'), bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    
    return img_name

def process_voc_dataset(num_samples=NUM_SAMPLES, prompts=DEFAULT_PROMPTS):
    """
    处理VOC数据集的图像并生成分割结果。
    
    Args:
        num_samples: 要处理的样本数量
        prompts: 用于分割的文本提示列表
    """
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载配置
    cfg = compose(config_name=CONFIG_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 构建模型
    model = build_model(cfg.model, class_names=prompts)
    
    # 加载检查点
    assert os.path.isfile(CHECKPOINT_PATH), f"检查点文件不存在: {CHECKPOINT_PATH}"
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    # 关闭模板的使用，提高推理质量
    model.clip_backbone.decode_head.use_templates = False
    
    # 显式更新模型的词汇表，确保使用我们的提示
    model.clip_backbone.decode_head.update_vocab(prompts)
    
    # 设置模型
    model.eval()
    model.to(device)
    model.apply_found = True
    
    # 读取VOC验证集图像列表
    val_file = "data/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt"
    with open(val_file, 'r') as f:
        image_ids = [line.strip() for line in f.readlines()]
    
    # 随机选择样本
    selected_ids = random.sample(image_ids, min(num_samples, len(image_ids)))
    
    print(f"将处理 {len(selected_ids)} 张 {DATASET_NAME.upper()} 数据集图像:")
    for i, img_id in enumerate(selected_ids):
        img_path = f"data/VOCdevkit/VOC2012/JPEGImages/{img_id}.jpg"
        print(f"{i+1}. 处理图像: {img_id}")
        
        # 处理图像并保存结果
        try:
            img_name = visualize_per_image(img_path, prompts, model, device, OUTPUT_DIR)
            print(f"   已保存结果到: {OUTPUT_DIR}/{img_name}_*.png")
        except Exception as e:
            print(f"   处理图像时出错: {str(e)}")
    
    print(f"\n所有结果已保存到: {OUTPUT_DIR}/")
    print("生成的文件包括:")
    print("  - *_original.png: 原始图像")
    print("  - *_ours.png: 分割结果")
    print("  - *_labels.png: 类别标签")

if __name__ == "__main__":
    # 如果命令行提供了参数，则使用命令行参数
    if len(sys.argv) > 1:
        num_samples = int(sys.argv[1])
    else:
        num_samples = NUM_SAMPLES
        
    # 使用默认提示词
    process_voc_dataset(num_samples=num_samples) 