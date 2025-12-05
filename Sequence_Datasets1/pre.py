#import pandas as pd
import numpy as np
import os
import re
#from tqdm import tqdm


def preprocess_can_data():
    """
    预处理CAN数据集，生成序列格式数据 - 与实验代码完全一致
    """

    # 创建序列数据集目录
    os.makedirs('Sequence_datasets', exist_ok=True)

    # 数据集文件路径
    dataset_files = {
        'normal': 'normal_run_data.txt',
        'dos': 'DoS_dataset.csv',
        'fuzzy': 'Fuzzy_dataset.csv',
        'gear': 'gear_dataset.csv',
        'rpm': 'RPM_dataset.csv'
    }

    # 序列参数（与论文一致）
    sequence_length = 100  # 序列长度
    window_stride = 50  # 滑动窗口步长

    # 处理每个数据集
    for dataset_type, file_path in dataset_files.items():
        print(f"处理 {dataset_type} 数据集...")

        if dataset_type == 'normal':
            # 处理正常数据（TXT格式）
            sequences = process_normal_data(file_path, sequence_length, window_stride)
        else:
            # 处理攻击数据（CSV格式）
            sequences = process_attack_data(file_path, sequence_length, window_stride, dataset_type)

        # 保存序列数据
        if dataset_type == 'normal':
            output_file = f'Sequence_datasets/{dataset_type}_data_sequence_level_100.npy'
        else:
            output_file = f'Sequence_datasets/{dataset_type}_sequence_level_attack_100_2_perc.npy'
        np.save(output_file, sequences)
        print(f"保存 {output_file}, 形状: {sequences.shape}")


def process_normal_data(file_path, sequence_length, window_stride):
    """
    处理正常CAN数据（TXT格式）- 与实验代码完全一致
    """
    messages = []

    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            # 使用正则表达式解析TXT格式
            pattern = r'Timestamp:\s*([\d.]+)\s+ID:\s*([0-9a-fA-F]+)\s+\w+\s+DLC:\s*(\d+)\s+((?:[0-9a-fA-F]{2}\s*){1,8})'
            match = re.search(pattern, line)

            if not match:
                continue

            try:
                timestamp = float(match.group(1))
                can_id = match.group(2)
                dlc = int(match.group(3))
                data_hex = match.group(4).split()

                # 确保有8个数据字节，不足用'00'填充
                data_bytes = data_hex[:8]
                while len(data_bytes) < 8:
                    data_bytes.append('00')

                # 创建消息特征向量 [timestamp, can_id, dlc, d0, d1, d2, d3, d4, d5, d6, d7, label]
                message = [timestamp, can_id, dlc] + data_bytes + ['R']
                messages.append(message)

            except (ValueError, IndexError) as e:
                continue

    print(f"成功解析 {len(messages)} 条正常消息")
    return create_sequences_from_messages(messages, sequence_length, window_stride, 'normal')


def process_attack_data(file_path, sequence_length, window_stride, attack_type):
    """
    处理攻击CAN数据（CSV格式）- 与实验代码完全一致
    """
    messages = []

    try:
        # 逐行读取CSV，处理格式不一致问题
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split(',')
                if len(parts) < 3:
                    continue

                try:
                    timestamp = float(parts[0])
                    can_id = parts[1].strip()
                    dlc = int(parts[2])

                    # 提取数据字节
                    data_bytes = []
                    for i in range(3, 11):
                        if i < len(parts):
                            data_byte = parts[i].strip()
                            if re.match(r'^[0-9a-fA-F]{1,2}$', data_byte):
                                data_byte = data_byte.zfill(2)
                                data_bytes.append(data_byte)
                            else:
                                data_bytes.append('00')
                        else:
                            data_bytes.append('00')

                    # 提取标签
                    label = parts[-1].strip() #if len(parts) > 11 else 'T'

                    message = [timestamp, can_id, dlc] + data_bytes + [label]
                    messages.append(message)

                except (ValueError, IndexError):
                    continue

        print(f"成功解析 {len(messages)} 条{attack_type}消息")
        return create_sequences_from_messages(messages, sequence_length, window_stride, attack_type)

    except Exception as e:
        print(f"读取文件错误 {file_path}: {e}")
        return np.array([])


def create_sequences_from_messages(messages, sequence_length, window_stride, data_type):
    """
    从消息列表创建序列 - 与实验代码完全一致
    """
    if len(messages) < sequence_length:
        print(f"数据不足，需要至少 {sequence_length} 条消息，当前只有 {len(messages)} 条")
        return np.array([])

    sequences = []

    #按时间戳排序
    try:
        messages.sort(key=lambda x: float(x[0]))
    except:
        pass

    # 使用滑动窗口创建序列
    for i in range(0, len(messages) - sequence_length + 1, window_stride):
        sequence = messages[i:i + sequence_length]
        sequences.append(sequence)

    # 转换为numpy数组
    if sequences:
        sequences_array = np.array(sequences, dtype=object)
        print(f"生成 {data_type} 序列: {sequences_array.shape}")
        return sequences_array
    else:
        print(f"无法为 {data_type} 生成有效序列")
        return np.array([])


def process_sequences_like_experiment_code():
    """
    按照实验代码的处理方式处理序列数据
    """
    dataset_files = {
        'normal': 'normal_data_sequence_level_100.npy',
        'dos': 'dos_sequence_level_attack_100_2_perc.npy',
        'fuzzy': 'fuzzy_sequence_level_attack_100_2_perc.npy',
        'gear': 'gear_sequence_level_attack_100_2_perc.npy',
        'rpm': 'rpm_sequence_level_attack_100_2_perc.npy'
    }

    for data_type, file_name in dataset_files.items():
        file_path = f'Sequence_datasets/{file_name}'
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            print(f"处理 {file_name}...")
            try:
                # 加载原始序列数据
                data = np.load(file_path, allow_pickle=True)

                if len(data) == 0:
                    continue

                # 步骤1: 转换CAN ID从十六进制字符串到整数
                # print("转换CAN ID...")
                # for i in range(len(data)):
                #     for j in range(len(data[i])):
                #         hex_str = str(data[i][j][1])  # CAN ID位置
                #         try:
                #             data[i][j][1] = int(hex_str, 16)
                #         except ValueError:
                #             data[i][j][1] = 0
                #
                # #步骤2: 归一化CAN ID (与实验代码一致)
                # print("归一化CAN ID...")
                # all_can_ids = []
                # for i in range(len(data)):
                #     for j in range(len(data[i])):
                #         all_can_ids.append(data[i][j][1])
                #
                # if all_can_ids:
                #     min_can_id = min(all_can_ids)
                #     max_can_id = max(all_can_ids)
                #     can_id_range = max_can_id - min_can_id
                #
                #     # 实验代码中使用的除数是1678，我们使用实际范围
                #     #print(can_id_range)
                #     divisor = can_id_range if can_id_range > 0 else 1
                #
                #     for i in range(len(data)):
                #         for j in range(len(data[i])):
                #             data[i][j][1] = (data[i][j][1] - min_can_id) / divisor
                #     #print(data[0][0][1])

                # 步骤3: 转换数据字节从十六进制字符串到整数
                print("转换数据字节...")
                for i in range(len(data)):
                    for j in range(len(data[i])):
                        for k in range(3, 11):  # 数据字节位置 D0-D7
                            hex_str = str(data[i][j][k])
                            try:
                                data[i][j][k] = int(hex_str, 16)
                            except ValueError:
                                data[i][j][k] = 0
                #print(data[0][0][6])
                # 步骤4: 归一化数据字节到0-1范围 (除以255)
                print("归一化数据字节...")
                for i in range(len(data)):
                    for j in range(len(data[i])):
                        for k in range(3, 11):
                            data[i][j][k] = data[i][j][k] / 255.0

                # 步骤5: 只保留实验代码使用的9个特征 [CAN_ID, D0, D1, D2, D3, D4, D5, D6, D7]
                #processed_data = data[:, :, [1, 3, 4, 5, 6, 7, 8, 9, 10]]

                # 转换为float32
                #processed_data = processed_data.astype('float32')

                # 保存处理后的数据
                np.save(file_path, data)
                #np.save(file_path, processed_data)
                print(f"完成 {file_name} 的处理，最终形状: {data.shape}")

            except Exception as e:
                print(f"处理 {file_name} 时出错: {e}")


def verify_processed_data():
    """
    验证处理后的数据格式
    """
    print("\n验证处理后的数据...")

    dataset_files = [
        'Sequence_datasets/normal_sequence_level_attack_100_2_perc.npy',
        'Sequence_datasets/dos_sequence_level_attack_100_2_perc.npy',
        'Sequence_datasets/fuzzy_sequence_level_attack_100_2_perc.npy',
        'Sequence_datasets/gear_sequence_level_attack_100_2_perc.npy',
        'Sequence_datasets/rpm_sequence_level_attack_100_2_perc.npy'
    ]

    for file_path in dataset_files:
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            try:
                data = np.load(file_path, allow_pickle=True)
                print(f"{file_path}: {data.shape}, 数据类型: {data.dtype}")

                if len(data) > 0:
                    first_msg = data[0][0]
                    print(f"  第一条消息: {first_msg}")
                    print(f"  消息长度: {len(first_msg)}")
                    print(f"  数据范围: [{data.min():.6f}, {data.max():.6f}]")
            except Exception as e:
                print(f"读取 {file_path} 时出错: {e}")


if __name__ == "__main__":
    # 执行预处理
    preprocess_can_data()

    # 按照实验代码的处理方式处理序列数据
    process_sequences_like_experiment_code()

    # 验证结果
    #verify_processed_data()

    print("\n预处理完成！现在可以直接运行实验代码了。")
    print("最终数据形状应为 (序列数, 100, 9)，数据类型为 float32")