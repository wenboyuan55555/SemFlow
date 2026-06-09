import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import sys
import matplotlib
matplotlib.use('Agg')
plt.style.use('seaborn-v0_8-whitegrid')
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

# 添加代码目录到系统路径
sys.path.append('/home/wenby/experiment/Llama3.2/baseline/code')

# 导入TRGVAE模型和相关函数
from TRGVAE import TRGVAE, encode_time_steps, TimeSeriesDataset

# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 设置环境变量
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# 加载数据
def load_target_data(target_grid_ids=[59, 270], sequence_length=168):
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)

    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    # 确保时间步长匹配
    assert len(time_steps) == sequence_length
    
    # 创建标准化器并拟合所有数据
    inflow_scaler = StandardScaler()
    inflow_scaler.fit(raw_inflow.reshape(-1, 1))
    
    poi_scaler = StandardScaler()
    poi_scaler.fit(raw_poi)

    # 对所有数据进行标准化
    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 获取目标网格的索引
    target_indices = []
    target_raw_inflow = []
    
    for grid_id in target_grid_ids:
        grid_indices = np.where(poi[:, 0] == grid_id)[0]
        if len(grid_indices) > 0:
            idx = grid_indices[0]
            target_indices.append(idx)
            target_raw_inflow.append(raw_inflow[idx])
        else:
            # 如果未找到网格ID，打印警告
            print(f"Warning: Grid ID {grid_id} not found, skipping.")
    
    target_raw_inflow = np.array(target_raw_inflow)
    
    # 创建目标网格的数据集
    target_dataset = TimeSeriesDataset(
        time_steps, 
        norm_inflow[target_indices], 
        norm_poi[target_indices], 
        np.array(target_indices), 
        sequence_length
    )
    
    return target_dataset, inflow_scaler, poi_scaler, target_raw_inflow, time_steps, target_indices

# 数据验证函数
def validate_output(predictions, time_steps, grid_ids):
    """
    验证输出数据的格式和有效性
    
    Args:
        predictions: 模型预测结果
        time_steps: The time steps
        grid_ids: List of grid IDs
    
    Returns:
        bool: Whether the data is valid
    """
    # 检查维度
    if predictions.shape[0] != len(grid_ids):
        print(f"Error: Prediction dimensions do not match grid count: {predictions.shape[0]} vs {len(grid_ids)}")
        return False
    
    if predictions.shape[1] != len(time_steps):
        print(f"Error: Prediction time steps do not match input: {predictions.shape[1]} vs {len(time_steps)}")
        return False
    
    # 检查是否有无效值
    if np.isnan(predictions).any():
        print("Error: NaN values in predictions")
        return False
    
    if np.isinf(predictions).any():
        print("Error: Infinite values in predictions")
        return False
    
    # 检查数值范围
    if np.min(predictions) < 0:
        print(f"Warning: Negative values in predictions: Min value = {np.min(predictions)}")
        # 将负值截断为0
        predictions[predictions < 0] = 0
    
    print("Data validation passed!")
    return True

# 绘制对比图函数
def plot_comparison(time_steps, true_values, pred_values, grid_id, output_path):
    """
    绘制预测结果与真实值的对比图
    
    Args:
        time_steps: 时间步
        true_values: 真实值
        pred_values: 预测值
        grid_id: 网格ID
        output_path: 输出路径
    """
    plt.figure(figsize=(14, 8))
    
    # 创建时间索引
    time_indices = np.arange(len(time_steps))
    
    # 绘制真实值和预测值
    plt.plot(time_indices, true_values, color='#1f77b4', label='Ground Truth', linewidth=2.5, alpha=0.9)
    plt.plot(time_indices, pred_values, color='#ff7f0e', label='Prediction', linewidth=2.5, linestyle='--', alpha=0.9)
    
    # 填充差异区域
    plt.fill_between(time_indices, true_values, pred_values, color='#ff7f0e', alpha=0.2)
    
    # 设置图表样式
    plt.title(f'Grid {grid_id} - Traffic Flow Prediction', fontsize=16, fontweight='bold')
    plt.xlabel('Time Steps', fontsize=14)
    plt.ylabel('Traffic Flow Volume', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='upper right', fontsize=12)
    
    # 设置轴刻度
    plt.xticks(np.arange(0, len(time_steps), 24), fontsize=12)
    plt.yticks(fontsize=12)
    
    # 添加额外信息
    plt.figtext(0.02, 0.02, f"TRGVAE Model Prediction", fontsize=10, alpha=0.7)
    
    # 保存图形
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 目标网格ID
    target_grid_ids = [59, 270]
    
    # 加载数据
    target_dataset, inflow_scaler, poi_scaler, raw_inflow, time_steps, target_indices = load_target_data(target_grid_ids)
    
    print(f"Data loaded successfully, target grids: {target_grid_ids}")
    print(f"Target grid indices: {target_indices}")
    
    # 创建数据加载器
    data_loader = DataLoader(
        target_dataset,
        batch_size=len(target_indices),
        shuffle=False
    )
    
    # 加载模型
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TRGVAE/TRGVAE_best_model.pth'
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型实例
    model = TRGVAE(num_grids=2655, hidden_dim=256, latent_dim=128, seq_length=168)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully: {model_path}")
    
    # 进行预测
    predictions = []
    with torch.no_grad():
        for batch in data_loader:
            batch = {
                k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                else v.to(device) 
                for k, v in batch.items()
            }
            
            # 模型推理
            pred, _, _ = model(
                batch['grid_id'],
                batch['time_features'],
                batch['poi']
            )
            
            # 反标准化预测结果
            pred_denorm = inflow_scaler.inverse_transform(
                pred.cpu().numpy().reshape(-1, 1)
            ).reshape(pred.shape[0], -1)
            
            predictions.append(pred_denorm)
    
    # 合并预测结果
    predictions = np.concatenate(predictions, axis=0)
    
    print(f"Prediction completed, shape: {predictions.shape}")
    
    # 验证输出数据
    valid = validate_output(predictions, time_steps, target_grid_ids)
    if not valid:
        print("Warning: Output data validation failed, but will continue to save results")
    
    # 创建输出目录
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/TRGVAE'
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建数据目录
    data_dir = '/home/wenby/experiment/Llama3.2/baseline/output/data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 保存预测结果为CSV
    results_df = pd.DataFrame()
    results_df['time_step'] = range(len(time_steps))
    
    for i, grid_id in enumerate(target_grid_ids):
        results_df[f'grid_{grid_id}'] = predictions[i]
    
    # 检查CSV格式
    expected_columns = ['time_step', 'grid_59', 'grid_270']
    missing_columns = [col for col in expected_columns if col not in results_df.columns]
    if missing_columns:
        print(f"Warning: CSV is missing expected columns: {missing_columns}")
    
    # 保存CSV文件
    csv_path = f'{data_dir}/TRGVAE.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"Prediction results saved to: {csv_path}")
    print(f"CSV preview (first 5 rows):\n{results_df.head()}")
    
    # 绘制预测结果与真实值的对比图
    for i, grid_id in enumerate(target_grid_ids):
        fig_path = f'{output_dir}/grid_{grid_id}_prediction.png'
        plot_comparison(
            time_steps, 
            raw_inflow[i], 
            predictions[i], 
            grid_id, 
            fig_path
        )
        print(f"Prediction plot for grid {grid_id} saved to: {fig_path}")

if __name__ == "__main__":
    main() 