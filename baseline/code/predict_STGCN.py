import numpy as np
import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import sys

# 添加代码目录到路径中
sys.path.append('/home/wenby/experiment/Llama3.2/baseline/code')

# 导入STGCN模型和相关函数
from STGCN import STGCN, encode_time_steps, build_graph

# 设置环境变量
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# 设置设备
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def load_test_data():
    # 加载原始数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)

    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    # 获取时间特征
    time_features = encode_time_steps(time_steps)

    # 将时间特征转换为Tensor
    time_features_tensor = torch.tensor(time_features, dtype=torch.float32).to(device)

    return time_steps, raw_inflow, raw_poi, time_features_tensor

def predict_specific_grids(model, grid_ids, time_features, poi_features, inflow_scaler):
    model.eval()
    
    # 创建一个batch，包含指定的网格ID
    batch_size = len(grid_ids)
    grid_id_tensor = torch.tensor(grid_ids, dtype=torch.long).to(device)
    
    # 为每个网格重复时间特征
    time_features_expanded = time_features.unsqueeze(0).expand(batch_size, -1, -1)
    
    # 准备POI特征
    poi_tensor = torch.tensor(poi_features[grid_ids], dtype=torch.float32).to(device)
    
    # 预测
    with torch.no_grad():
        predictions, _, _ = model(grid_id_tensor, time_features_expanded, poi_tensor)
    
    # 将预测转换回原始比例
    predictions_np = predictions.cpu().numpy()
    predictions_original_scale = inflow_scaler.inverse_transform(predictions_np.reshape(-1, 1)).reshape(predictions_np.shape)
    
    return predictions_original_scale

def plot_predictions(time_steps, real_values, predictions, grid_id, save_path):
    plt.figure(figsize=(12, 6))
    plt.plot(time_steps, real_values, label='Real Values', marker='o', linestyle='-', alpha=0.7)
    plt.plot(time_steps, predictions, label='Predictions', marker='x', linestyle='--', alpha=0.7)
    plt.xlabel('Time Step')
    plt.ylabel('Flow')
    plt.title(f'Grid {grid_id} Flow Prediction vs Real Values')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # 加载测试数据
    time_steps, raw_inflow, raw_poi, time_features_tensor = load_test_data()
    
    # 目标网格ID
    target_grid_ids = [59, 270]
    
    # 加载模型
    model = STGCN(num_grids=2655, hidden_dim=256, seq_length=168, num_nodes=10)
    checkpoint = torch.load('/home/wenby/experiment/Llama3.2/baseline/model/STGCN/STGCN_best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # 创建训练网格ID的标准化器
    # 假设我们用所有数据来拟合标准化器，实际中应该只用训练集
    inflow_scaler = StandardScaler()
    inflow_scaler.fit(raw_inflow.reshape(-1, 1))
    
    poi_scaler = StandardScaler()
    poi_scaler.fit(raw_poi)
    
    # 标准化POI数据
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 预测目标网格
    predictions = predict_specific_grids(model, target_grid_ids, time_features_tensor, norm_poi, inflow_scaler)
    
    # 准备CSV数据
    csv_data = {
        'time_step': list(range(168)),
        'grid_59': predictions[0],
        'grid_270': predictions[1]
    }
    
    # 创建DataFrame并保存CSV
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/data'
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(csv_data)
    df.to_csv(f'{output_dir}/STGCN.csv', index=False)
    
    # 创建图表目录
    plot_dir = '/home/wenby/experiment/Llama3.2/baseline/output/STGCN'
    os.makedirs(plot_dir, exist_ok=True)
    
    # 为每个网格绘制预测vs真实值的图表
    for i, grid_id in enumerate(target_grid_ids):
        # 获取该网格的真实流量数据
        real_values = raw_inflow[grid_id]
        
        # 绘制并保存图表
        plot_path = f'{plot_dir}/grid_{grid_id}_prediction.png'
        plot_predictions(range(168), real_values, predictions[i], grid_id, plot_path)
    
    print(f"预测完成。结果已保存到 {output_dir}/STGCN.csv")
    print(f"网格59的预测图表已保存到 {plot_dir}/grid_59_prediction.png")
    print(f"网格270的预测图表已保存到 {plot_dir}/grid_270_prediction.png")

if __name__ == "__main__":
    main() 