import os
import sys
import random
from typing import List, Tuple

# 添加项目根目录到路径，以便导入其他模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms as T
from hydra import compose, initialize
from matplotlib.colors import LinearSegmentedColormap

from models.builder import build_model
from helpers.visualization import mask2rgb
from segmentation.datasets.pascal_context import PascalContextDataset

# 配置常量
DATASET_NAME = "voc"
OUTPUT_DIR = "./results/affinity"  # 固定输出目录
CHECKPOINT_PATH = "./checkpoints/last.pt"  # 检查点路径
CONFIG_NAME = "clip_dinoiser.yaml"  # 配置文件名
DEFAULT_PROMPTS = ["background", "person", "animal", "vehicle", "object", "plant"]  # 默认提示词

# 初始化配置
initialize(config_path="../configs", version_base=None)
PALETTE = list(PascalContextDataset.PALETTE)

def create_heatmap_cmap():
    """创建热力图颜色映射"""
    colors = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0)]
    return LinearSegmentedColormap.from_list('affinity_cmap', colors)

def visualize_affinity(file_path: str, model: torch.nn.Module, device: str, output_dir: str, 
                      point_coords: Tuple[int, int] = None):
    """
    可视化patch-to-patch affinity矩阵并将结果保存到输出目录。
    
    Args:
        file_path: [str] 图像文件路径
        model: [torch.nn.module] 用于推理的加载模型
        device: "cpu" 或 "cuda"
        output_dir: [str] 输出目录
        point_coords: [Tuple[int, int]] 可选，要可视化affinity的特定点坐标 (x, y)
    """
    assert os.path.isfile(file_path), f"文件不存在: {file_path}"
    
    # 获取图像名称（不带路径和扩展名）
    img_name = os.path.basename(file_path).split('.')[0]
    
    # 加载并转换图像
    img = Image.open(file_path).convert('RGB')
    img_tens = T.PILToTensor()(img).unsqueeze(0).to(device) / 255.

    h, w = img_tens.shape[-2:]
    
    # 使用模型进行推理并获取分割结果
    with torch.no_grad():
        # 获取DINO特征和相关性矩阵
        img_tens_padded = model.make_input_divisible(img_tens)
        feats, (h_featmap, w_featmap) = model.get_dino_features(img_tens)
        
        # 计算affinity矩阵
        B = img_tens.shape[0]
        corrs = torch.matmul(feats.permute(0, 2, 1), feats).reshape(B, h_featmap, w_featmap, h_featmap * w_featmap)
        
        # 获取分割结果
        output = model(img_tens).cpu()
        output_resized = F.interpolate(output, scale_factor=model.vit_patch_size, mode="bilinear",
                               align_corners=False)[..., :h, :w]
        segmentation = output_resized[0].argmax(dim=0)
        mask = mask2rgb(segmentation, PALETTE)
    
    # 如果没有指定点，则选择图像中心点
    if point_coords is None:
        point_x = w_featmap // 2
        point_y = h_featmap // 2
    else:
        # 将图像坐标转换为特征图坐标
        point_x = min(point_coords[0] // model.vit_patch_size, w_featmap - 1)
        point_y = min(point_coords[1] // model.vit_patch_size, h_featmap - 1)
    
    # 获取该点的affinity map
    point_idx = point_y * w_featmap + point_x
    affinity_map = corrs[0, :, :, point_idx].reshape(h_featmap, w_featmap).cpu().numpy()
    
    # 将affinity map调整为原始图像大小
    affinity_map_resized = np.repeat(np.repeat(affinity_map, model.vit_patch_size, axis=0), 
                                     model.vit_patch_size, axis=1)
    affinity_map_resized = affinity_map_resized[:h, :w]
    
    # 创建可视化图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    axes[0].imshow(img)
    axes[0].set_title('原始图像')
    axes[0].scatter(point_coords[0] if point_coords else point_x * model.vit_patch_size, 
                   point_coords[1] if point_coords else point_y * model.vit_patch_size, 
                   c='red', s=50, marker='x')
    axes[0].axis('off')
    
    # Affinity热力图
    cmap = create_heatmap_cmap()
    im = axes[1].imshow(affinity_map_resized, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title(f'Patch-to-Patch Affinity')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 分割结果
    axes[2].imshow(mask)
    axes[2].set_title('分割结果')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{img_name}_affinity.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    
    # 额外保存一个单独的热力图
    plt.figure(figsize=(8, 8))
    plt.imshow(affinity_map_resized, cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{img_name}_affinity_only.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    # 保存原始图像与热力图叠加的效果
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.imshow(affinity_map_resized, cmap=cmap, alpha=0.7, vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{img_name}_affinity_overlay.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    return img_name

def process_voc_images(num_samples=1, prompts=DEFAULT_PROMPTS, point_coords=None):
    """
    处理VOC数据集的图像并生成affinity可视化结果。
    
    Args:
        num_samples: 要处理的样本数量
        prompts: 用于分割的文本提示列表
        point_coords: 可选，要可视化affinity的特定点坐标 (x, y)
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
    
    # 加载DINO和FOUND模型
    model.load_teachers()
    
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
            img_name = visualize_affinity(img_path, model, device, OUTPUT_DIR, point_coords)
            print(f"   已保存结果到: {OUTPUT_DIR}/{img_name}_*.png")
        except Exception as e:
            print(f"   处理图像时出错: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print(f"\n所有结果已保存到: {OUTPUT_DIR}/")
    print("生成的文件包括:")
    print("  - *_affinity.png: 包含原图、热力图和分割结果的组合图")
    print("  - *_affinity_only.png: 只有热力图")
    print("  - *_affinity_overlay.png: 热力图叠加在原图上")

def interactive_point_selection():
    """交互式选择图像上的点"""
    # 这个功能在命令行环境中不可用，我们使用默认点
    return None

if __name__ == "__main__":
    # 如果命令行提供了参数，则使用命令行参数
    if len(sys.argv) > 1:
        num_samples = int(sys.argv[1])
    else:
        num_samples = 1
    
    # 使用默认提示词和默认点坐标处理图像
    process_voc_images(num_samples=num_samples)
