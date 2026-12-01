import torch #for tensor
import torch.nn as nn #module for nn creation
from torch.utils.data import DataLoader #to transfer data in nn by batches
from torchvision import datasets #load existing datasets
from torchvision.transforms import ToTensor #transform photo in tensor
import time
import matplotlib.pyplot as plt

if torch.cuda.is_available(): #try to acess GPU cuda
    print(torch.cuda.get_device_name(0))
    device=torch.device('cuda')
else:
    print("Use CPU")
