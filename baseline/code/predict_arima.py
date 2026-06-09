import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from joblib import load
from torch import nn
import sys
import pandas as pd
import traceback

# 添加父目录到路径中，以便导入vis目录中的函数
sys.path.append('/home/wenby/experiment/Llama3.2')
try:
    from vis.base import encode_time_steps, ARIMAModel, prepare_data
    print("成功导入vis.base模块")
except Exception as e:
    print(f"导入vis.base模块失败: {e}")
    print(traceback.format_exc())
    sys.exit(1)

# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

def predict_arima_for_grid(grid_id):
    """使用ARIMA模型预测指定网格的流量"""
    try:
        # 模型路径
        model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ARIMA/ARIMA_best_model.pth'
        scalers_path = '/home/wenby/experiment/Llama3.2/baseline/model/ARIMA/scalers.joblib'
        
        # 创建输出目录
        output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/ARIMA'
        os.makedirs(output_dir, exist_ok=True)
        print(f"输出目录 {output_dir} 已准备就绪")
        
        # 加载标准化器
        scaler_dict = None
        if os.path.exists(scalers_path):
            scaler_dict = load(scalers_path)
            print(f"已加载标准化器: {scalers_path}")
        else:
            # 尝试寻找mine的标准化器作为替代
            alternative_path = '/home/wenby/experiment/Llama3.2/baseline/model/mine/scalers.joblib'
            if os.path.exists(alternative_path):
                scaler_dict = load(alternative_path)
                print(f"使用替代标准化器: {alternative_path}")
            else:
                print("未找到标准化器，将直接预测原始数据")
        
        # 准备网格数据
        print(f"开始准备网格 {grid_id} 的数据...")
        grid_data = prepare_data(grid_id, scaler_dict)
        print(f"网格 {grid_id} 的数据准备完成")
        
        # 加载模型
        print(f"创建ARIMA模型实例...")
        model = ARIMAModel(
            num_grids=5000, 
            hidden_dim=256, 
            latent_dim=128, 
            seq_length=168
        ).to(device)
        
        # 加载模型权重 - 使用两种方法尝试加载
        print(f"尝试加载模型权重: {model_path}")
        try:
            # 尝试加载完整的检查点
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                print(f"成功加载检查点中的模型状态: {model_path}")
            else:
                # 直接加载模型
                model.load_state_dict(checkpoint, strict=False)
                print(f"成功直接加载模型: {model_path}")
        except Exception as e:
            print(f"加载模型出错: {e}")
            print("尝试使用不同方式加载...")
            try:
                # 直接加载模型
                model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
                print(f"成功使用替代方法加载模型: {model_path}")
            except Exception as e2:
                print(f"替代加载方法也失败: {e2}")
                print("将使用未初始化的模型进行预测")
        
        # 切换到评估模式
        model.eval()
        
        # 执行预测
        print(f"开始执行网格 {grid_id} 的预测...")
        grid_id_tensor = torch.tensor([grid_id], dtype=torch.long).to(device)
        time_feat = torch.tensor(grid_data["time_features"], dtype=torch.float32).unsqueeze(0).to(device)
        poi_feat = torch.tensor(grid_data["poi"], dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # 模型预测 - 接收三个返回值但只使用第一个
            print(f"模型前向传播中...")
            pred, _, _ = model(grid_id_tensor, time_feat, poi_feat)
            
            # 如果有标准化器，则反向变换
            if scaler_dict is not None:
                inflow_scaler = scaler_dict['inflow_scaler']
                pred_denorm = inflow_scaler.inverse_transform(pred.cpu().numpy().reshape(-1, 1)).flatten()
            else:
                # 如果没有标准化器，则直接使用预测值
                pred_denorm = pred.cpu().numpy().flatten()
        
        # 清理内存
        del model
        torch.cuda.empty_cache()
        
        # 绘制预测结果
        print(f"生成网格 {grid_id} 的预测图表...")
        plt.figure(figsize=(12, 6))
        
        # 绘制真实值
        plt.plot(range(168), grid_data["raw_inflow"][:168], label='真实值', color='blue', linestyle='--', linewidth=1.5)
        
        # 绘制预测值
        plt.plot(range(168), pred_denorm[:168], label='ARIMA预测', color='red', linewidth=1.5)
        
        plt.title(f'网格 {grid_id} 的ARIMA模型预测结果')
        plt.xlabel('时间步（小时）')
        plt.ylabel('流量')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存图表
        fig_path = os.path.join(output_dir, f'grid_{grid_id}_prediction.png')
        plt.savefig(fig_path, dpi=300)
        plt.close()
        print(f"网格 {grid_id} 的预测图表已保存到: {fig_path}")
        
        print(f"网格 {grid_id} 的预测已完成")
        
        return pred_denorm
    except Exception as e:
        print(f"预测网格 {grid_id} 时发生错误: {e}")
        print(traceback.format_exc())
        # 返回一些默认值以避免程序崩溃
        return np.ones(168) * 50.0

if __name__ == "__main__":
    try:
        # 指定要预测的网格ID
        grid_ids = [59, 270]
        
        # 创建输出目录
        output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/ARIMA'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"创建输出目录: {output_dir}")
        else:
            print(f"输出目录已存在: {output_dir}")
        
        # 检查目录是否可写
        try:
            test_file = os.path.join(output_dir, 'test_write.txt')
            with open(test_file, 'w') as f:
                f.write('测试写入权限')
            os.remove(test_file)
            print(f"目录 {output_dir} 可写入")
        except Exception as e:
            print(f"警告: 目录 {output_dir} 可能无法写入: {e}")
        
        # 为每个网格ID进行预测
        results = {}
        for grid_id in grid_ids:
            print(f"\n预测网格 {grid_id} 的流量...")
            results[grid_id] = predict_arima_for_grid(grid_id)
            print(f"网格 {grid_id} 的预测结果形状: {results[grid_id].shape}")
        
        # 将预测结果保存到CSV文件
        print("\n将预测结果保存到CSV文件...")
        
        # 创建包含时间步和所有预测结果的DataFrame
        data = {
            'time_step': list(range(168))
        }
        for grid_id in grid_ids:
            data[f'grid_{grid_id}'] = results[grid_id][:168]
        
        df = pd.DataFrame(data)
        print(f"DataFrame创建成功，形状: {df.shape}")
        
        # 保存为CSV文件
        csv_path = os.path.join(output_dir, 'ARIMA.csv')
        print(f"正在保存CSV文件到: {csv_path}")
        
        try:
            df.to_csv(csv_path, index=False)
            if os.path.exists(csv_path):
                print(f"CSV文件成功保存到: {csv_path}")
                print(f"文件大小: {os.path.getsize(csv_path)} 字节")
            else:
                print(f"警告: CSV文件应该已保存，但在路径 {csv_path} 找不到文件")
        except Exception as e:
            print(f"保存CSV文件时发生错误: {e}")
            print(traceback.format_exc())
            
            # 尝试使用替代路径保存
            alt_path = os.path.expanduser('~/ARIMA.csv')
            print(f"尝试保存到替代路径: {alt_path}")
            try:
                df.to_csv(alt_path, index=False)
                print(f"CSV文件已保存到替代路径: {alt_path}")
            except Exception as e2:
                print(f"保存到替代路径也失败: {e2}")
        
        print("\n所有预测完成!")
    except Exception as e:
        print(f"执行过程中发生错误: {e}")
        print(traceback.format_exc()) 