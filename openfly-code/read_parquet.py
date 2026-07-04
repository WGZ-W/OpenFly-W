



import pandas as pd

# 读取 Parquet 文件
df = pd.read_parquet(r"D:\Server\OpenFlyData\liujunli_1___OpenFly\raw\traj\env_airsim_16\astar_data\high_long\2025-01-18_23-41-14_868754.parquet")

# 显示前几行
print(df.head())

# 查看列信息
print(df.info())