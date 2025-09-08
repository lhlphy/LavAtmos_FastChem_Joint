import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 读取数据
matrix = np.array([[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
                   [2, 2, 2, 2, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2]])
# matrix = np.load('condensate_matrix_index.npy')  # 读取k1*k2维数组
k1, k2 = matrix.shape  # 获取矩阵维度

# 假设 temperature 和 vaporized_array 已定义
temperature = np.arange(1500,3100,100)  # 示例温度数组
vaporized_array = ['BSE', 'Solar']  # 示例vaporized数组

# 获取矩阵中唯一的整数值
unique_values = np.unique(matrix)
num_colors = len(unique_values)

# 定义颜色映射
colors = plt.cm.get_cmap('tab10', num_colors)  
color_dict = {val: colors(i) for i, val in enumerate(unique_values)}

# ⚡ 关键修改：把原始值映射到 0,1,2,... 索引
value_to_index = {val: i for i, val in enumerate(unique_values)}
matrix_mapped = np.vectorize(value_to_index.get)(matrix)

# 创建颜色映射
cmap = ListedColormap([color_dict[val] for val in unique_values])

# 绘图
plt.figure(figsize=(10, 3))
im = plt.imshow(matrix_mapped, cmap=cmap, interpolation='nearest')

# 设置x轴和y轴标尺
plt.xticks(ticks=np.arange(k2), labels=[f'{t:.0f}' for t in temperature], rotation=45)
plt.yticks(ticks=np.arange(k1), labels=[f'{v}' for v in vaporized_array])

# 设置轴标签
plt.xlabel('Surface temperature (K)')
# plt.ylabel('Vaporized')

# 图例
plot_species_cond = ['Fe(s,l)', 'MgSiO3(s,l)', 'Mg2SiO4(s,l)', 
                     'Al2O3(s,l)', 'CaO(s,l)', 'SiO(s)', 'SiO2(s,l)', 'CaTiO3(s)']
legend_elements = [Patch(facecolor=color_dict[val], label=f'{plot_species_cond[val]}') 
                   for val in unique_values]
plt.legend(handles=legend_elements, title='Index Values', 
           bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig("./My_tool/domain_condensate.png", dpi=300)
plt.show()
