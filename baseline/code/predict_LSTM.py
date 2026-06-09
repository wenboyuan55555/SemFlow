import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import matplotlib.pyplot as plt
from joblib import load
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 导入LSTM模型
from LSTM import LSTMTimeSeriesModel, encode_time_steps

class SingleGridDataset(Dataset):
    """单个网格的数据集"""
    def __init__(self, grid_id, time_steps, time_features, poi_feature):
        self.grid_id = grid_id
        self.time_steps = time_steps
        self.time_features = time_features
        self.poi_feature = poi_feature

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {
            "grid_id": torch.tensor(self.grid_id, dtype=torch.long),
            "time_features": torch.tensor(self.time_features, dtype=torch.float32),
            "poi": torch.tensor(self.poi_feature, dtype=torch.float32)
        }

def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    # 目标网格ID
    target_grid_ids = [59, 270]
    
    # 加载保存的scalers
    scalers = load('/home/wenby/experiment/Llama3.2/baseline/model/LSTM/scalers.joblib')
    inflow_scaler = scalers['inflow_scaler']
    poi_scaler = scalers['poi_scaler']
    
    # 加载模型
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/LSTM/LSTM_best_model.pth'
    model = LSTMTimeSeriesModel(num_grids=5000, hidden_dim=512, seq_length=168)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 准备时间特征
    time_features = encode_time_steps(time_steps)
    
    # 存储预测结果
    predictions = {}
    true_values = {}
    
    # 为每个目标网格进行预测
    for grid_id in target_grid_ids:
        # 获取真实值
        true_inflow = raw_inflow[grid_id]
        true_values[grid_id] = true_inflow
        
        # 对POI数据进行标准化
        norm_poi = poi_scaler.transform(raw_poi[grid_id].reshape(1, -1)).flatten()
        
        # 创建数据集和数据加载器
        dataset = SingleGridDataset(grid_id, time_steps, time_features, norm_poi)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        
        # 进行预测
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                pred = model(batch['grid_id'], batch['time_features'], batch['poi'])
                
                # 反向转换回原始数据分布
                pred_np = pred.cpu().numpy().reshape(-1, 1)
                pred_denorm = inflow_scaler.inverse_transform(pred_np).flatten()
                
                # 存储预测结果
                predictions[grid_id] = pred_denorm
    
    # 创建结果目录
    os.makedirs('/home/wenby/experiment/Llama3.2/baseline/output/LSTM', exist_ok=True)
    os.makedirs('/home/wenby/experiment/Llama3.2/baseline/output/data', exist_ok=True)
    
    # 保存预测结果为CSV
    results_df = pd.DataFrame({
        'time_step': np.arange(168),
        'grid_59': predictions[59],
        'grid_270': predictions[270]
    })
    
    results_df.to_csv('/home/wenby/experiment/Llama3.2/baseline/output/data/LSTM.csv', index=False)
    
    # 绘制预测结果与真实值的对比图
    for grid_id in target_grid_ids:
        plt.figure(figsize=(10, 6))
        plt.plot(time_steps, true_values[grid_id], label='True Values', marker='o', linestyle='-', markersize=3)
        plt.plot(time_steps, predictions[grid_id], label='Predictions', marker='x', linestyle='--', markersize=3)
        plt.xlabel('Time Step')
        plt.ylabel('Flow')
        plt.title(f'Grid {grid_id} Flow Prediction')
        plt.legend()
        plt.grid(True)
        
        # 保存图像
        plt.savefig(f'/home/wenby/experiment/Llama3.2/baseline/output/LSTM/grid_{grid_id}_prediction.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Prediction completed. Results saved to CSV and plots generated.")

if __name__ == "__main__":
    main() 