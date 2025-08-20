# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""
Implements the Generalized R-CNN framework
"""

from collections import OrderedDict
import torch
from torch import nn
import numpy as np
import cv2
from torchvision.transforms import ToPILImage

save_index = 0

def restore_box(box, input_shape):
    box_restore = torch.zeros_like(box)
    print("input shape", input_shape)
    # 恢复宽高到原始尺寸
    box_restore[:, [0, 2]] = box[:, [0, 2]] * input_shape[1]  # 恢复 x 和 w 到原始图像宽度
    box_restore[:, [1, 3]] = box[:, [1, 3]] * input_shape[0]  # 恢复 y 和 h 到原始图像高度

    # 恢复中心点为左上角和右下角
    # 序号为0、1部分是中心点，2、3部分是宽和高
    box_restore[:, 0:2] = box_restore[:, 0:2] - box_restore[:, 2:4] / 2  # 还原为左上角
    box_restore[:, 2:4] = box_restore[:, 0:2] + box_restore[:, 2:4]      # 还原为右下角

    return box_restore

def add_mask_via_polyfill(pos):
    array = np.zeros((384, 640), dtype=np.uint8)

    trapezoid = np.array(pos, dtype=np.float32)

    trapezoid = np.int32(trapezoid)

    cv2.fillPoly(array, [trapezoid], 1)

    array_expanded = np.stack([array] * 3, axis=0)  # 复制到3个通道
    # array_expanded = np.expand_dims(array_expanded, axis=0) 

    return array_expanded

class GeneralizedRCNN(nn.Module):
    """
    Main class for Generalized R-CNN.

    Arguments:
        backbone (nn.Module):
        rpn (nn.Module):
        heads (nn.Module): takes the features + the proposals from the RPN and computes
            detections / masks from it.
        transform (nn.Module): performs the data transformation from the inputs to feed into
            the model
    """

    def __init__(self, backbone, rpn, roi_heads, transform):
        super(GeneralizedRCNN, self).__init__()
        self.transform = transform
        self.backbone = backbone
        self.rpn = rpn
        self.roi_heads = roi_heads

    def forward(self, images, targets=None):
        """
        Arguments:
            images (list[Tensor]): images to be processed
            targets (list[Dict[Tensor]]): ground-truth boxes present in the image (optional)

        Returns:
            result (list[BoxList] or dict[Tensor]): the output from the model.
                During training, it returns a dict[Tensor] which contains the losses.
                During testing, it returns list[BoxList] contains additional fields
                like `scores`, `labels` and `mask` (for Mask R-CNN models).

        """
        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")
        #assert len(images) == 1, 'Batch size of Cascade RCNN must be 1.'

        original_image_sizes = [img.shape[-2:] for img in images]
        images, targets = self.transform(images, targets)
        print(targets)
        alpha= 500
        alpha = 1000
        eps = 1
        # for FGSM
        # alpha = 0.05
        # alpha = 0.2
        # steps= 600
        steps= 120
        random_start = False
        eps_for_division=1e-10
        # loss = nn.CrossEntropyLoss()
        
        # masks = torch.zeros_like(adv_images)
        # masks[:, :, 378:482, 118:490] = 1
        # pos = [[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]]
        # pos = [[435,510], [865,510], [1183,645], [142,645]]
        pos = [[199, 219], [443, 219], [550, 330.5], [83.5, 330.5]]
        
        # pos = [[xmin_mask.item(), ymin_mask.item()], [xmax_mask.item(), ymin_mask.item()], 
            #    [xmax_mask.item(), ymax_mask.item()], [xmin_mask.item(), ymax_mask.item()]]
        mask_array = add_mask_via_polyfill(pos)
        masks = torch.Tensor(mask_array).int().cuda()

        adv_images = images
        origin_images = images.tensors.clone().detach().cuda() 
        print("tensor shape: ", adv_images.tensors.shape)
        for step in range(steps):
            adv_images.tensors.requires_grad = True
        
            features = self.backbone(adv_images.tensors)
            if isinstance(features, torch.Tensor):
                features = OrderedDict([(0, features)])
            proposals, proposal_losses = self.rpn(adv_images, features, targets)

            # 训练
            if self.training:
                proposals_1, detector_losses_1 = self.roi_heads[0](features, proposals, adv_images.image_sizes, targets)
                proposals_2, detector_losses_2 = self.roi_heads[1](features, proposals_1, adv_images.image_sizes, targets)
                proposals_3, detector_losses_3 = self.roi_heads[2](features, proposals_2, adv_images.image_sizes, targets)
            else:
                results_1, detector_losses_1 = self.roi_heads[0](features, proposals, adv_images.image_sizes, targets)
                results_2, detector_losses_2 = self.roi_heads[1](features, results_1['cascade_proposals'], adv_images.image_sizes, targets)
                results_3, detector_losses_3 = self.roi_heads[2](features, results_2['cascade_proposals'], adv_images.image_sizes, targets)

            # 测试
            if not self.training:
                class_logits = (results_1['class_logits'] + \
                                results_2['class_logits'] + \
                                results_3['class_logits']) / 3
                box_regression = results_3['box_regression']
                proposals = results_3['proposals']
                boxes, scores, labels = self.roi_heads[-1].postprocess_detections(class_logits, box_regression, proposals, adv_images.image_sizes)
                num_images = len(boxes)
                detections = []
                for i in range(num_images):
                    detections.append(
                        dict(
                            boxes=boxes[i],
                            labels=labels[i],
                            scores=scores[i],
                        )
                    )

                detections = self.transform.postprocess(detections, adv_images.image_sizes, original_image_sizes)

            losses = {}
            for k in detector_losses_1.keys():
                detector_losses_1[k] += detector_losses_2[k] * 0.5 +  detector_losses_3[k] * 0.25 
            for k in proposal_losses.keys():
                proposal_losses[k] = proposal_losses[k] * 30
            # print(proposal_losses)
            losses.update(detector_losses_1)
            losses.update(proposal_losses)

            if self.training:
                loss = sum(l for l in losses.values())
                
                if step % 20 == 0:
                    print("Loss: ", loss.item())
                grad = torch.autograd.grad(
                    loss, adv_images.tensors, retain_graph=False, create_graph=False
                )[0]
                grad_norms = (
                    torch.norm(grad.view(1, -1), p=2, dim=1)
                    + eps_for_division
                )  # nopep8
                grad = grad / grad_norms.view(1, 1, 1)
                # print("mask shape", masks.shape)
                grad = grad * masks
                # adv_images = adv_images.detach() - alpha * grad
                adv_images.tensors = adv_images.tensors.detach() - alpha * grad.sign()

                delta = adv_images.tensors - origin_images
                delta = torch.clamp(delta, min=-eps, max=eps)
                # delta_norms = torch.norm(delta.view(1, -1), p=2, dim=1)
                # factor = eps / delta_norms
                # factor = torch.min(factor, torch.ones_like(delta_norms))
                # delta = delta * factor.view(-1, 1, 1, 1)
                adv_images.tensors = torch.clamp(origin_images + delta, min=0, max=1).detach()
                if step == steps-1:
                    global save_index
                    print("save_PGD_image, index: ", save_index)
                    # print(adv_images - images)
                    to_pil = ToPILImage()
                    # image = to_pil(x)
                    for i in range(len(adv_images.tensors)):
                        single_image = adv_images.tensors[i]  # 选择第 i 张图像
                        single_image = single_image  # 转换为 (28, 28)
                        image = to_pil(single_image)  # 转换为 PIL 图像
                        # image.save(f"image_{i}.png")  # 保存图像
                        image.save(f"./adv_imgs/gbgs/{save_index}.jpg")
                        save_index += 1
        return losses

    # return detections
