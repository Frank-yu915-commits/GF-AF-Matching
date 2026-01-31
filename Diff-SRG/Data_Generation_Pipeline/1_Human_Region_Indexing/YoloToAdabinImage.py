import os
import numpy as np
from PIL import Image
from ultralytics import YOLO


# YOLO model
model = YOLO("/home/max/mastersProject/MastersProject/yolo11n.pt")

image_folder = "/home/tianyi/phd/video_data/zzh/0/01/images/sample_video"