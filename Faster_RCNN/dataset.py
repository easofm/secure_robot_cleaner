import torch, torchvision

import os

class VOC_Detection(torch.utils.data.Dataset):
    def __init__(self, root, year, image_set, download, transforms, use_diff):
        self.dataset = torchvision.datasets.VOCDetection(root, year, image_set, download)
        self.transforms = transforms
        self.use_diff = use_diff
        
        # self.VOC_LABELS = ('__background__', # always index 0
        #                    'bobbypin','bracelet','earphonewired','earpiece','gumpaper','hairtie','necklace','needle','receipt','ring','rubberband','usb')
        self.VOC_LABELS = ('__background__', # always index 0
                           'clothes','battery','mask','papertissue','pen','ribbon','safetypin','shoelace','straw','toy','twine','usbcable','watch','wettissue','stationery')
        
    def __getitem__(self, idx):
        img, target = self.dataset[idx]
        labels, bboxs = [], []
        flag = False
        for info in target['annotation']['object']:
            if self.use_diff or (int(info['difficult']) == 0):
                # print(info['name'])
                labels.append(self.VOC_LABELS.index(info['name']))
                # Make pixel indexes 0-based
                
                bboxs.append(torch.FloatTensor([float(info['bndbox']['xmin'])-1, float(info['bndbox']['ymin'])-1, 
                                                float(info['bndbox']['xmax'])-1, float(info['bndbox']['ymax'])-1]))
                flag = True
        if not flag:
            print(target['annotation']['filename'])
        labels, bboxs = torch.tensor(labels, dtype=int), torch.stack(bboxs, dim=0)
        if self.transforms: img, bboxs = self.transforms(img, bboxs)
        return img, labels, bboxs

    def __len__(self):
        return len(self.dataset)