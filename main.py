import torch

from data import generate_gmm_data
from visualize import visualize_points

device = torch.device("cuda:0")


data = generate_gmm_data(10000, 2, 3, seed=1)
data = data.to(device)
visualize_points(data)