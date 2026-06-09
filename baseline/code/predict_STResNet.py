import numpy as np
import torch
from torch.utils.data import Dataset
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import pandas as pd
import sys
from pathlib import Path

# 添加STResNet.py所在的目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from STResNet import STResNet, encode_time_steps

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

def load_target_data(target_grids=[59, 270]):
    """
    加载目标网格的数据
    """
    # 加载原始数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)

    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    # 训练集上的标准化
    inflow_scaler = StandardScaler()
    grid_ids = np.arange(raw_inflow.shape[0])
    np.random.shuffle(grid_ids)
    train_size = int(0.7 * len(grid_ids))
    train_ids = grid_ids[:train_size]
    inflow_scaler.fit(raw_inflow[train_ids].reshape(-1, 1))
    
    poi_scaler = StandardScaler()
    poi_scaler.fit(raw_poi[train_ids])

    # 标准化整个数据集
    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)

    # 提取目标网格的数据
    target_data = {}
    for grid_id in target_grids:
        # 检查网格ID是否在范围内
        if grid_id < 0 or grid_id >= len(raw_inflow):
            print(f"警告：网格ID {grid_id} 超出范围，最大网格ID为 {len(raw_inflow)-1}")
            continue
        
        target_data[grid_id] = {
            'grid_id': grid_id,
            'norm_inflow': norm_inflow[grid_id],
            'raw_inflow': raw_inflow[grid_id],
            'norm_poi': norm_poi[grid_id],
            'time_steps': time_steps
        }
    
    return target_data, inflow_scaler, poi_scaler

def predict_target_grids(model_path, target_data, inflow_scaler, output_dir):
    """
    使用训练好的模型对目标网格进行预测
    """
    # 设备配置
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型实例
    model = STResNet(num_grids=2655, hidden_dim=256, seq_length=168, 
                    map_height=10, map_width=10, channels=64, num_residual_units=2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 预测结果存储
    predictions = {}
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_dir), exist_ok=True)
    
    with torch.no_grad():
        # 对每个目标网格进行预测
        for grid_id, data in target_data.items():
            # 准备输入数据
            grid_id_tensor = torch.tensor([grid_id], dtype=torch.long).to(device)
            time_features = encode_time_steps(data['time_steps'])
            time_features_tensor = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
            poi_tensor = torch.tensor(data['norm_poi'], dtype=torch.float32).unsqueeze(0).to(device)
            
            # 模型预测
            pred, _, _ = model(grid_id_tensor, time_features_tensor, poi_tensor)
            
            # 转换预测结果回原始规模
            pred_np = pred.cpu().numpy().reshape(-1, 1)
            pred_original = inflow_scaler.inverse_transform(pred_np).flatten()
            
            # 保存预测结果
            predictions[grid_id] = {
                'prediction': pred_original,
                'ground_truth': data['raw_inflow']
            }
    
    # 构建输出数据框
    output_data = {'time_step': list(range(168))}
    
    for grid_id, data in predictions.items():
        output_data[f'grid_{grid_id}'] = data['prediction']
    
    # 创建并保存CSV
    df = pd.DataFrame(output_data)
    df.columns = ['time_step'] + [f'grid_{grid_id}' for grid_id in target_data.keys()]
    
    # 重命名列以符合要求的格式
    df.rename(columns={
        'grid_59': 'grid_59',
        'grid_270': 'grid_270'
    }, inplace=True)
    
    # 保存到CSV
    df.to_csv(output_dir, index=False)
    print(f"预测结果已保存到 {output_dir}")
    
    return predictions

def plot_predictions(predictions, output_dir):
    """
    绘制预测结果与真实值的对比图
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 绘制每个网格的预测结果
    for grid_id, data in predictions.items():
        plt.figure(figsize=(12, 6))
        
        # 获取预测值和真实值
        pred = data['prediction']
        truth = data['ground_truth']
        
        # 创建时间步
        time_steps = list(range(len(pred)))
        
        # 绘制折线图
        plt.plot(time_steps, truth, 'b-', label='Ground Truth', linewidth=2)
        plt.plot(time_steps, pred, 'r--', label='Prediction', linewidth=2)
        
        # 设置图表格式
        plt.xlabel('Time Step')
        plt.ylabel('Flow')
        plt.title(f'Grid {grid_id} Flow Prediction')
        plt.legend()
        plt.grid(True)
        
        # 保存图表
        output_path = os.path.join(output_dir, f'grid_{grid_id}_prediction.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"对比图已保存到 {output_path}")

def main():
    # 目标网格ID
    target_grids = [59, 270]
    
    # 模型路径
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/STResNet/STResNet_best_model.pth'
    
    # 输出目录
    output_csv = '/home/wenby/experiment/Llama3.2/baseline/output/data/STResNet.csv'
    output_plot_dir = '/home/wenby/experiment/Llama3.2/baseline/output/STResNet/'
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    os.makedirs(output_plot_dir, exist_ok=True)
    
    # 加载目标网格数据
    print("正在加载目标网格数据...")
    target_data, inflow_scaler, poi_scaler = load_target_data(target_grids)
    
    # 预测目标网格流量
    print("正在预测目标网格流量...")
    predictions = predict_target_grids(model_path, target_data, inflow_scaler, output_csv)
    
    # 绘制预测结果与真实值的对比图
    print("正在绘制对比图...")
    plot_predictions(predictions, output_plot_dir)
    
    print("全部完成!")

if __name__ == "__main__":
    main() 