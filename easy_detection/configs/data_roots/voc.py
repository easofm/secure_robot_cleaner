import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

class Data(object):
    data_format = 'VOC'
    voc_root = 'datasets/VOCdevkit_robot_cleaner_adv/VOC2007/'
    # voc_root = 'datasets/VOCdevkit_gbgs_adv/VOC2007/'
    train_split = 'train.txt'
    val_split = 'test.txt' 
    
    # gbgs
    # class_names = ['bobbypin','bracelet','earphonewired','earpiece','gumpaper','hairtie','necklace','needle','receipt','ring','rubberband','usb']
    # robot_cleaner
    class_names = ['clothes','battery','mask','papertissue','pen','ribbon','safetypin','shoelace','straw','toy','twine','usbcable','watch','wettissue','stationery']

    img_format = 'jpg'

