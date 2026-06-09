import numpy as np
import torch
from torch.utils.data import Dataset
import os
import matplotlib.pyplot as plt
from joblib import load
import pandas as pd
import sys
sys.path.append('/home/wenby/experiment/Llama3.2/baseline/code')
from Transformer import TransformerTimeSeriesModel, encode_time_steps

# 设置只使用CUDA设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '3'

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

class SingleGridDataset(Dataset):
    def __init__(self, grid_id, time_steps, inflow_data, poi_data):
        self.grid_id = grid_id
        self.time_steps = time_steps
        self.time_features = encode_time_steps(time_steps)
        self.inflow_data = inflow_data
        self.poi_data = poi_data

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {
            "grid_id": torch.tensor(self.grid_id, dtype=torch.long),
            "time_features": torch.tensor(self.time_features, dtype=torch.float32),
            "poi": torch.tensor(self.poi_data, dtype=torch.float32),
            "target_inflow": torch.tensor(self.inflow_data, dtype=torch.float32)
        }

def main():
    # 路径设置
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Transformer/Transformer_best_model.pth'
    scalers_path = '/home/wenby/experiment/Llama3.2/baseline/model/Transformer/scalers.joblib'
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output'
    output_data_dir = os.path.join(output_dir, 'data')
    output_plot_dir = os.path.join(output_dir, 'Transformer')
    
    # 确保输出目录存在
    os.makedirs(output_data_dir, exist_ok=True)
    os.makedirs(output_plot_dir, exist_ok=True)
    
    # 加载数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    # 找到网格59和270的索引
    grid_ids = poi[:, 0].astype(int)
    grid_59_idx = np.where(grid_ids == 59)[0][0]
    grid_270_idx = np.where(grid_ids == 270)[0][0]
    
    # 加载标准化器
    scalers = load(scalers_path)
    inflow_scaler = scalers['inflow_scaler']
    poi_scaler = scalers['poi_scaler']
    
    # 获取网格59和270的真实流量和POI数据
    grid_59_inflow = raw_inflow[grid_59_idx]
    grid_270_inflow = raw_inflow[grid_270_idx]
    grid_59_poi = raw_poi[grid_59_idx]
    grid_270_poi = raw_poi[grid_270_idx]
    
    # 标准化数据
    norm_grid_59_inflow = inflow_scaler.transform(grid_59_inflow.reshape(-1, 1)).reshape(-1)
    norm_grid_270_inflow = inflow_scaler.transform(grid_270_inflow.reshape(-1, 1)).reshape(-1)
    norm_grid_59_poi = poi_scaler.transform(grid_59_poi.reshape(1, -1)).reshape(-1)
    norm_grid_270_poi = poi_scaler.transform(grid_270_poi.reshape(1, -1)).reshape(-1)
    
    # 创建数据集
    grid_59_dataset = SingleGridDataset(59, time_steps, norm_grid_59_inflow, norm_grid_59_poi)
    grid_270_dataset = SingleGridDataset(270, time_steps, norm_grid_270_inflow, norm_grid_270_poi)
    
    # 加载模型
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = TransformerTimeSeriesModel(num_grids=5000, hidden_dim=512, seq_length=168)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 进行预测
    with torch.no_grad():
        # 网格59预测
        batch = grid_59_dataset[0]
        batch = {k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) for k, v in batch.items()}
        pred_59 = model(batch['grid_id'].unsqueeze(0), batch['time_features'].unsqueeze(0), batch['poi'].unsqueeze(0)).squeeze(0)
        
        # 网格270预测
        batch = grid_270_dataset[0]
        batch = {k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) for k, v in batch.items()}
        pred_270 = model(batch['grid_id'].unsqueeze(0), batch['time_features'].unsqueeze(0), batch['poi'].unsqueeze(0)).squeeze(0)
    
    # 逆标准化预测值
    pred_59_inverse = inflow_scaler.inverse_transform(pred_59.cpu().numpy().reshape(-1, 1)).reshape(-1)
    pred_270_inverse = inflow_scaler.inverse_transform(pred_270.cpu().numpy().reshape(-1, 1)).reshape(-1)
    
    # 创建DataFrame并保存结果
    results_df = pd.DataFrame({
        'time_step': np.arange(len(time_steps)),
        'grid_59': pred_59_inverse,
        'grid_270': pred_270_inverse
    })
    
    # 保存预测结果到CSV
    csv_path = os.path.join(output_data_dir, 'Transformer.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"预测结果已保存到 {csv_path}")
    
    # 绘制预测结果图形
    plt.figure(figsize=(12, 6))
    plt.plot(np.arange(len(time_steps)), grid_59_inflow, 'b-', label='Ground Truth')
    plt.plot(np.arange(len(time_steps)), pred_59_inverse, 'r--', label='Prediction')
    plt.title('Grid 59 Traffic Flow Prediction')
    plt.xlabel('Time Step')
    plt.ylabel('Traffic Flow')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_plot_dir, 'grid_59_prediction.png'), dpi=300, bbox_inches='tight')
    
    plt.figure(figsize=(12, 6))
    plt.plot(np.arange(len(time_steps)), grid_270_inflow, 'b-', label='Ground Truth')
    plt.plot(np.arange(len(time_steps)), pred_270_inverse, 'r--', label='Prediction')
    plt.title('Grid 270 Traffic Flow Prediction')
    plt.xlabel('Time Step')
    plt.ylabel('Traffic Flow')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_plot_dir, 'grid_270_prediction.png'), dpi=300, bbox_inches='tight')
    
    print("预测图表已保存。")

if __name__ == "__main__":
    main() 