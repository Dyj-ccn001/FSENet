import torch
import random
import numpy as np
import time
import functools


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
def timeit(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()  
        result = func(*args, **kwargs)  
        end_time = time.time()  
        elapsed_time = end_time - start_time  
        print(f"Function '{func.__name__}' executed in {elapsed_time:.6f} seconds")
        return result 
    return wrapper
