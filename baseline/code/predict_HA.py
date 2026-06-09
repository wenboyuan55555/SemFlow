import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Dataset
import sys
sys.path.append('/home/wenby/experiment/Llama3.2/baseline/code')

# 导入HA模型需要的函数和类
from HA import (HistoricalAverage, encode_time_steps, 
                TimeSeriesDataset, load_data, set_seed)

# 设置随机种子确保结果可复现
set_seed(42)

# 创建输出目录
output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/HA'
os.makedirs(output_dir, exist_ok=True)

# 设置设备
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def main():
    # 加载数据
    _, _, test_set, inflow_scaler, poi_scaler = load_data(sequence_length=168)
    
    # 从原始数据中获取时间步和原始流量数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    # 获取网格59和270的原始数据
    grid_59_data = raw_inflow[59]
    grid_270_data = raw_inflow[270]
    
    # 归一化处理
    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 创建特定网格的数据集
    target_grids = [59, 270]
    time_features = encode_time_steps(time_steps)
    
    # 创建模型并加载训练好的参数
    model = HistoricalAverage(num_grids=2655, hidden_dim=256, latent_dim=128, seq_length=168)
    
    # 加载最佳模型
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/HA/HA_best_model.pth'
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 存储预测结果
    predictions = {}
    
    with torch.no_grad():
        for grid_id in target_grids:
            # 准备网格ID的输入
            grid_id_tensor = torch.tensor([grid_id], dtype=torch.long).to(device)
            
            # 准备时间特征输入
            time_features_tensor = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
            
            # 准备POI特征输入
            poi_tensor = torch.tensor(norm_poi[grid_id], dtype=torch.float32).unsqueeze(0).to(device)
            
            # 进行预测
            pred, _, _ = model(grid_id_tensor, time_features_tensor, poi_tensor)
            
            # 将预测值转换回原始尺度
            pred_np = pred.cpu().numpy().reshape(-1, 1)
            pred_original = inflow_scaler.inverse_transform(pred_np).flatten()
            
            # 存储预测结果
            predictions[f'grid_{grid_id}'] = pred_original
    
    # 创建一个包含时间步和预测结果的DataFrame
    results_df = pd.DataFrame({
        'time_step': range(168),
        'grid_59': predictions['grid_59'],
        'grid_270': predictions['grid_270']
    })
    
    # 保存结果到CSV文件
    csv_path = os.path.join(output_dir, 'HA.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"预测结果已保存到: {csv_path}")
    
    # 绘制并保存预测vs真实值的对比图
    for grid_id in target_grids:
        plt.figure(figsize=(12, 6))
        plt.plot(range(168), raw_inflow[grid_id], 'b-', label='真实值')
        plt.plot(range(168), predictions[f'grid_{grid_id}'], 'r--', label='预测值')
        plt.title(f'网格 {grid_id} 流量预测对比')
        plt.xlabel('时间步')
        plt.ylabel('流量')
        plt.legend()
        plt.grid(True)
        
        # 保存图表
        plot_path = os.path.join(output_dir, f'grid_{grid_id}_prediction.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"网格 {grid_id} 的预测图表已保存到: {plot_path}")

if __name__ == "__main__":
    main() 