import os
import logging
import datetime
import torch.distributed as dist

def setup_logger(log_dir):
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0
    logger = logging.getLogger(f"Process_{rank}")
    logger.setLevel(logging.INFO)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    logging.getLogger().handlers.clear()

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"LOG_training_rank_{rank}_{current_time}.txt" 
    log_dir = log_dir
    log_path = os.path.join(log_dir, log_filename)

    file_handler = logging.FileHandler(log_path, mode='a')
    #file_formatter = logging.Formatter(f"[Rank {rank}] %(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_formatter = logging.Formatter(
        f"[Rank {rank}] %(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter) 
    logger.addHandler(file_handler) 

    return logger