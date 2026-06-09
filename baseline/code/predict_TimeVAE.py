import os
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from joblib import load
import sys
import matplotlib as mpl

# 确保图表中没有中文字符
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans']

# 导入TimeVAE模型
sys.path.append('/home/wenby/experiment/Llama3.2/baseline/code')
from TimeVAE import TimeVAE, encode_time_steps, CompleteTimeSeriesDataset, load_data

# 设置环境变量以使用指定GPU
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

# 设置随机种子以确保可复现性
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 主预测函数
def predict_with_timevae():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载原始数据以获取真实值和时间步
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    # 获取训练集、验证集、测试集和标准化器
    _, _, _, inflow_scaler, poi_scaler = load_data(sequence_length=168)
    
    # 标准化原始数据
    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 找到网格59和270的索引
    # 注意：根据poi数据中的grid_id确定正确的索引
    grid_ids_map = poi[:, 0].astype(np.int32)
    grid_59_idx = np.where(grid_ids_map == 59)[0][0]
    grid_270_idx = np.where(grid_ids_map == 270)[0][0]
    
    # 获取这两个网格的真实值
    grid_59_true = raw_inflow[grid_59_idx]
    grid_270_true = raw_inflow[grid_270_idx]
    
    # 编码时间特征
    time_features = encode_time_steps(time_steps)
    
    # 加载训练好的模型
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TimeVAE/TimeVAE_best_model.pth'
    
    # 定义季节性周期
    seasonal_periods = [(24, 24)]  # 只使用日周期
    
    # 创建模型 - 保持与训练时相同的参数
    model = TimeVAE(
        input_dim=64,
        hidden_dim=32,
        latent_dim=16,
        seq_length=168,
        num_grids=2655,
        poi_dim=14,
        trend_poly=0,
        seasonal_periods=seasonal_periods
    )
    
    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 准备预测数据
    grid_59_tensor = torch.tensor([grid_59_idx], dtype=torch.long).to(device)
    grid_270_tensor = torch.tensor([grid_270_idx], dtype=torch.long).to(device)
    time_feat_tensor = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
    poi_59_tensor = torch.tensor(norm_poi[grid_59_idx], dtype=torch.float32).unsqueeze(0).to(device)
    poi_270_tensor = torch.tensor(norm_poi[grid_270_idx], dtype=torch.float32).unsqueeze(0).to(device)
    
    # 进行预测
    print("Predicting for grid 59 and 270...")
    with torch.no_grad():
        # 网格59的预测
        reconstructed_59, _, _ = model(grid_59_tensor, time_feat_tensor, poi_59_tensor)
        # 网格270的预测
        reconstructed_270, _, _ = model(grid_270_tensor, time_feat_tensor, poi_270_tensor)
    
    # 将预测结果反标准化
    pred_59 = inflow_scaler.inverse_transform(reconstructed_59.cpu().numpy().reshape(-1, 1)).reshape(-1)
    pred_270 = inflow_scaler.inverse_transform(reconstructed_270.cpu().numpy().reshape(-1, 1)).reshape(-1)
    
    # 创建DataFrame并保存结果
    results_df = pd.DataFrame({
        'time_step': list(range(168)),
        'grid_59': pred_59,
        'grid_270': pred_270
    })
    
    # 确保输出目录存在
    os.makedirs('/home/wenby/experiment/Llama3.2/baseline/output/data', exist_ok=True)
    os.makedirs('/home/wenby/experiment/Llama3.2/baseline/output/TimeVAE', exist_ok=True)
    
    # 保存预测结果为CSV
    output_csv_path = '/home/wenby/experiment/Llama3.2/baseline/output/data/TimeVAE.csv'
    results_df.to_csv(output_csv_path, index=False)
    print(f"Prediction results saved to {output_csv_path}")
    
    # 生成对比可视化 - 网格59
    plt.figure(figsize=(12, 6))
    plt.plot(grid_59_true, label='Ground Truth', color='blue', linestyle='-')
    plt.plot(pred_59, label='TimeVAE Prediction', color='red', linestyle='--')
    plt.title('Grid 59 - Traffic Flow Prediction')
    plt.xlabel('Time Step')
    plt.ylabel('Traffic Flow')
    plt.legend()
    plt.tight_layout()
    
    # 保存图片
    plt.savefig('/home/wenby/experiment/Llama3.2/baseline/output/TimeVAE/grid_59_prediction.png', dpi=300)
    plt.close()
    
    # 生成对比可视化 - 网格270
    plt.figure(figsize=(12, 6))
    plt.plot(grid_270_true, label='Ground Truth', color='blue', linestyle='-')
    plt.plot(pred_270, label='TimeVAE Prediction', color='red', linestyle='--')
    plt.title('Grid 270 - Traffic Flow Prediction')
    plt.xlabel('Time Step')
    plt.ylabel('Traffic Flow')
    plt.legend()
    plt.tight_layout()
    
    # 保存图片
    plt.savefig('/home/wenby/experiment/Llama3.2/baseline/output/TimeVAE/grid_270_prediction.png', dpi=300)
    plt.close()
    
    print("Visualizations saved successfully.")

if __name__ == "__main__":
    # 清空CUDA缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    predict_with_timevae() 