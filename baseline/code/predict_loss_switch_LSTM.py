import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
import os
from joblib import load
import matplotlib
matplotlib.use('Agg')

# 导入原始模型定义
from loss_switch_LSTM import (
    TrafficFlowLSTM,
    encode_time_steps,
    CompleteTimeSeriesDataset
)

# 设置随机种子以确保可复现性
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 创建目录结构
output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/loss_switch_LSTM'
os.makedirs(output_dir, exist_ok=True)
data_output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/data'
os.makedirs(data_output_dir, exist_ok=True)

def predict():
    # 加载测试数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    sequence_length = 168  # 168个时间步
    
    # 目标网格ID
    target_grids = [59, 270]
    
    # 创建DataFrame来存储预测结果
    results_df = pd.DataFrame({'time_step': range(sequence_length)})
    
    # 加载模型和scaler
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/loss_switch_LSTM/loss_switch_LSTM_best_model.pth'
    scalers_path = '/home/wenby/experiment/Llama3.2/baseline/model/loss_switch_LSTM/scalers.joblib'
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件 {model_path} 不存在")
    if not os.path.exists(scalers_path):
        raise FileNotFoundError(f"Scaler文件 {scalers_path} 不存在")
    
    # 加载scalers
    scalers = load(scalers_path)
    inflow_scaler = scalers['inflow_scaler']
    poi_scaler = scalers['poi_scaler']
    
    # 标准化数据
    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrafficFlowLSTM(
        num_grids=5000,
        input_dim=12,  # 时间特征维度
        hidden_dim=128,
        seq_length=sequence_length
    )
    
    # 加载模型参数
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 预测目标网格的流量
    time_features = encode_time_steps(time_steps)
    time_features_tensor = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
    
    predictions = {}
    actual_values = {}
    
    for grid_id in target_grids:
        # 找到目标网格在数据集中的索引
        grid_idx = np.where(poi[:, 0] == grid_id)[0]
        if len(grid_idx) == 0:
            print(f"网格 {grid_id} 不在数据集中")
            continue
            
        grid_idx = grid_idx[0]
        
        # 获取POI特征
        grid_poi = norm_poi[grid_idx]
        grid_poi_tensor = torch.tensor(grid_poi, dtype=torch.float32).unsqueeze(0).to(device)
        
        # 获取网格ID
        grid_id_tensor = torch.tensor([grid_idx], dtype=torch.long).to(device)
        
        # 预测
        with torch.no_grad():
            pred = model(grid_id_tensor, time_features_tensor, grid_poi_tensor)
            
        # 反标准化预测结果
        pred_np = pred.cpu().numpy().squeeze()
        pred_denorm = inflow_scaler.inverse_transform(pred_np.reshape(-1, 1)).reshape(-1)
        
        # 保存预测结果和真实值
        predictions[grid_id] = pred_denorm
        actual_values[grid_id] = raw_inflow[grid_idx]
        
        # 添加到DataFrame，不包含"grid_"前缀
        results_df[f'{grid_id}'] = pred_denorm
        
        # 创建预测与真实值的对比图
        plt.figure(figsize=(12, 6))
        plt.plot(pred_denorm, label='Prediction', color='blue', linewidth=2)
        plt.plot(actual_values[grid_id], label='Ground Truth', color='red', linestyle='--', linewidth=2)
        plt.xlabel('Time Step')
        plt.ylabel('Traffic Flow')
        plt.title(f'Traffic Flow Prediction for Grid {grid_id}')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 保存图像
        plt.savefig(f'{output_dir}/grid_{grid_id}_prediction.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 重命名列，确保与要求的格式一致
    results_df.rename(columns={'59': 'grid_59', '270': 'grid_270'}, inplace=True)
    
    # 保存预测结果到CSV
    csv_path = f'{data_output_dir}/loss_switch_LSTM.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"已将预测结果保存到 {csv_path}")
    
    # 打印评估指标
    for grid_id in target_grids:
        if grid_id in predictions:
            pred = predictions[grid_id]
            actual = actual_values[grid_id]
            
            # 计算指标
            mse = np.mean((pred - actual) ** 2)
            mae = np.mean(np.abs(pred - actual))
            rmse = np.sqrt(mse)
            
            print(f"网格 {grid_id} 评估指标:")
            print(f"MSE: {mse:.4f}")
            print(f"MAE: {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")

if __name__ == "__main__":
    predict() 