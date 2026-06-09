import numpy as np
import torch
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr

# 添加代码路径以便导入模型定义
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 从DCRNN.py导入模型和辅助函数
from DCRNN import DCRNN, encode_time_steps, load_data, build_graph, set_seed

# 设置随机种子确保结果可复现
set_seed(42)

def load_model():
    """加载训练好的模型"""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/DCRNN/DCRNN_best_model.pth'
    
    # 初始化模型（与训练时使用相同的参数）
    model = DCRNN(num_grids=2655, poi_dim=14, time_dim=12, embed_dim=250, 
                 rnn_hidden_dim=64, num_nodes=10, k=2, seq_length=168)
    model.to(device)
    
    # 加载训练好的模型权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"成功加载模型，该模型在验证集上的PCC指标为: {checkpoint['val_pcc']:.4f}")
    return model, device

def predict_grid_flow(model, grid_id, inflow_scaler, poi_scaler, device):
    """使用模型预测特定网格的流量"""
    # 加载原始数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)
    
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    # 获取指定网格的数据
    grid_index = np.where(np.arange(raw_inflow.shape[0]) == grid_id)[0][0]
    grid_inflow = raw_inflow[grid_index]
    grid_poi = raw_poi[grid_index]
    
    # 对POI数据进行归一化
    norm_poi = poi_scaler.transform(grid_poi.reshape(1, -1)).flatten()
    
    # 对时间特征进行编码
    time_features = encode_time_steps(time_steps)
    
    # 准备模型输入
    model_input = {
        'grid_ids': torch.tensor([grid_id], dtype=torch.long).to(device),
        'time_features': torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device),
        'poi_features': torch.tensor(norm_poi, dtype=torch.float32).unsqueeze(0).to(device)
    }
    
    # 预测
    with torch.no_grad():
        predictions, _, _ = model(**model_input)
    
    # 将预测结果转回原始尺度
    pred_np = predictions.cpu().numpy().reshape(-1, 1)
    pred_denorm = inflow_scaler.inverse_transform(pred_np).flatten()
    
    return pred_denorm, grid_inflow

def save_results(predictions_59, predictions_270, true_59, true_270, time_steps):
    """保存预测结果到CSV文件"""
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/data'
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建DataFrame
    df = pd.DataFrame({
        'time_step': np.arange(len(time_steps)),
        'grid_59': predictions_59,
        'grid_270': predictions_270
    })
    
    # 保存为CSV
    output_path = os.path.join(output_dir, 'DCRNN.csv')
    df.to_csv(output_path, index=False)
    print(f"预测结果已保存到: {output_path}")
    
    # 计算指标
    pcc_59, _ = pearsonr(predictions_59, true_59)
    pcc_270, _ = pearsonr(predictions_270, true_270)
    mse_59 = np.mean((predictions_59 - true_59) ** 2)
    mse_270 = np.mean((predictions_270 - true_270) ** 2)
    mae_59 = np.mean(np.abs(predictions_59 - true_59))
    mae_270 = np.mean(np.abs(predictions_270 - true_270))
    
    print(f"网格59指标 - MSE: {mse_59:.4f} | MAE: {mae_59:.4f} | PCC: {pcc_59:.4f}")
    print(f"网格270指标 - MSE: {mse_270:.4f} | MAE: {mae_270:.4f} | PCC: {pcc_270:.4f}")

def plot_results(predictions_59, predictions_270, true_59, true_270, time_steps):
    """生成预测结果的可视化图表"""
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/DCRNN'
    os.makedirs(output_dir, exist_ok=True)
    
    # 绘制网格59的预测与真实值对比图
    plt.figure(figsize=(16, 6))
    plt.plot(true_59, label='真实值', color='blue', alpha=0.7)
    plt.plot(predictions_59, label='预测值', color='red', linestyle='--')
    plt.title('网格59流量预测结果', fontsize=14)
    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('流量', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 格式化x轴标签
    if len(time_steps) > 20:
        plt.xticks(np.arange(0, len(time_steps), len(time_steps)//10))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'grid_59_prediction.png'), dpi=300)
    
    # 绘制网格270的预测与真实值对比图
    plt.figure(figsize=(16, 6))
    plt.plot(true_270, label='真实值', color='blue', alpha=0.7)
    plt.plot(predictions_270, label='预测值', color='red', linestyle='--')
    plt.title('网格270流量预测结果', fontsize=14)
    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('流量', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 格式化x轴标签
    if len(time_steps) > 20:
        plt.xticks(np.arange(0, len(time_steps), len(time_steps)//10))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'grid_270_prediction.png'), dpi=300)
    
    print(f"预测图表已保存到: {output_dir}")

def main():
    """主函数"""
    # 指定目标网格ID
    target_grid_ids = [59, 270]
    
    # 加载数据集和标准化器
    train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    time_steps = inflow[0].astype(np.float32)
    
    # 加载模型
    model, device = load_model()
    
    # 对目标网格进行预测
    predictions_59, true_59 = predict_grid_flow(model, target_grid_ids[0], inflow_scaler, poi_scaler, device)
    predictions_270, true_270 = predict_grid_flow(model, target_grid_ids[1], inflow_scaler, poi_scaler, device)
    
    # 保存预测结果
    save_results(predictions_59, predictions_270, true_59, true_270, time_steps)
    
    # 绘制结果图表
    plot_results(predictions_59, predictions_270, true_59, true_270, time_steps)

if __name__ == "__main__":
    main() 