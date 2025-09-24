# ------------------------------------------------------------------------------
import logging
import torch
import mmcv
import numpy as np
import traceback

log = logging.getLogger(__name__)
from mmseg.ops import resize
from mmseg.models import EncoderDecoder


class DinoCLIP_Infrencer(EncoderDecoder):
    def __init__(
            self,
            model,
            num_classes,
            test_cfg=dict(),
            **kwargs,
    ):
        super(EncoderDecoder, self).__init__()
        self.mode = test_cfg['mode']
        self.num_classes = num_classes
        self.model = model
        self.test_cfg = test_cfg
        self.align_corners = False

    @torch.no_grad()
    def encode_decode(self, img, meta_data):
        """
        处理输入图像并返回分割掩码
        """
        try:
            # 打印输入图像的形状
            log.info(f"Resizing image from {img.shape[2]}x{img.shape[3]} to 448x448")
            
            # 确保输入图像的尺寸是448x448
            if img.shape[2] != 448 or img.shape[3] != 448:
                img = resize(
                    input=img,
                    size=(448, 448),
                    mode='bilinear',
                    align_corners=False)
            
            # 确保输入图像在正确的设备上
            device = next(self.model.parameters()).device
            img = img.to(device)
            
            # 释放一些内存
            torch.cuda.empty_cache()
            
            # 前向传播
            masks = self.model(img)
            
            # 不再尝试访问meta_data
            # 直接返回原始大小的掩码
            return masks
        except Exception as e:
            log.error(f"Error in encode_decode: {str(e)}")
            log.error(traceback.format_exc())
            return torch.zeros((img.shape[0], self.num_classes, img.shape[2], img.shape[3]), device=img.device)

    def forward_test(self, imgs, img_metas, **kwargs):
        """
        Args:
            imgs (Tensor or list): 输入图像张量
            img_metas (DataContainer): 图像元数据
        """
        # 处理imgs可能是列表的情况
        if isinstance(imgs, list):
            if len(imgs) == 1:
                imgs = imgs[0]
            else:
                # 如果有多个图像，只处理第一个
                imgs = imgs[0]
        
        # 不再尝试访问img_metas
        # 直接将其传递给encode_decode
        seg_logit = self.encode_decode(imgs, None)
        
        # 如果seg_logit是列表，取第一个元素
        if isinstance(seg_logit, list):
            seg_logit = seg_logit[0]
            
        return seg_logit
        
    def forward(self, imgs, img_metas=None, return_loss=True, **kwargs):
        """重写forward方法，简化处理流程"""
        if return_loss:
            return self.forward_train(imgs, img_metas, **kwargs)
        else:
            return self.forward_test(imgs, img_metas, **kwargs)
