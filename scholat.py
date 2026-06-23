import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 读取用户属性
attributes_dir = 'attributes'
attribute_files = os.listdir(attributes_dir)
attributes = {}

for file_name in attribute_files:
    user_id = file_name.split('.')[0]
    with open(os.path.join(attributes_dir, file_name), 'r', encoding='utf-8') as file:
        attributes[user_id] = file.read().strip().split()

# 读取用户关系
links_file = 'links.txt'
links_df = pd.read_csv(links_file, sep='\t', names=['user_id1', 'user_id2'])

# 读取词典
lexicons_file = 'lexicon.txt'
with open(lexicons_file, 'r', encoding='utf-8') as file:
    lexicons = file.read().strip().split('\n')

# 创建网络图
G = nx.Graph()

# 添加节点和节点属性
for user_id, attrs in attributes.items():
    G.add_node(user_id, attributes=attrs)

# 添加边和边属性
for index, row in links_df.iterrows():
    G.add_edge(row['user_id1'], row['user_id2'])


# 确保所有节点都有属性
# 新增部分
for node in G.nodes():
    if 'attributes' not in G.nodes[node]:
        G.nodes[node]['attributes'] = []

# 定义颜色映射函数
def get_color(attribute):
    np.random.seed(sum(map(ord, attribute)) % (2**32 - 1))
    return np.random.rand(3,)

# 绘制网络图
plt.figure(figsize=(12, 12))
pos = nx.spring_layout(G)
node_colors = [get_color(','.join(G.nodes[node]['attributes'])) for node in G]
node_sizes = [G.degree(node) * 10 for node in G]
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.6)
nx.draw_networkx_edges(G, pos, alpha=0.3)
plt.title('User Relationship Network with Attribute-Based Coloring')
plt.show()

# 计算并可视化节点度分布
degree_sequence = sorted([d for n, d in G.degree()], reverse=True)
plt.figure()
plt.hist(degree_sequence, bins=20)
plt.title('Degree Distribution')
plt.xlabel('Degree')
plt.ylabel('Frequency')
plt.show()

# 计算并可视化平均路径长度
components = list(nx.connected_components(G))
total_path_length = 0
total_pairs = 0
for component in components:
    subgraph = G.subgraph(component)
    total_path_length += nx.average_shortest_path_length(subgraph) * (len(component) * (len(component) - 1)) / 2
    total_pairs += (len(component) * (len(component) - 1)) / 2

average_path_length = total_path_length / total_pairs if total_pairs > 0 else float('inf')
print(f"Average Path Length: {average_path_length}")


# 计算并可视化聚类系数
clustering_coefficients = nx.clustering(G)
plt.figure()
plt.hist(list(clustering_coefficients.values()), bins=20)
plt.title('Clustering Coefficient Distribution')
plt.xlabel('Clustering Coefficient')
plt.ylabel('Frequency')
plt.show()

# 生成热力图
adj_matrix = nx.adjacency_matrix(G).todense()
plt.figure(figsize=(10, 10))
sns.heatmap(adj_matrix, cmap='coolwarm')
plt.title('User Relationship Heatmap')
plt.show()

# 用户属性关系图
attr_similarity = pd.DataFrame(index=attributes.keys(), columns=attributes.keys(), data=0)
for user_id1 in attributes:
    for user_id2 in attributes:
        if user_id1 != user_id2:
            similarity = len(set(attributes[user_id1]) & set(attributes[user_id2]))
            attr_similarity.loc[user_id1, user_id2] = similarity

plt.figure(figsize=(10, 10))
sns.heatmap(attr_similarity, cmap='viridis')
plt.title('User Attribute Similarity Heatmap')
plt.show()

# 分析六度关系理论
degrees_of_separation = []
for component in components:
    subgraph = G.subgraph(component)
    for node in subgraph:
        lengths = nx.single_source_shortest_path_length(subgraph, node)
        degrees_of_separation.extend(list(lengths.values()))

average_degrees_of_separation = sum(degrees_of_separation) / len(degrees_of_separation) if degrees_of_separation else float('inf')
print(f"Average Degrees of Separation: {average_degrees_of_separation}")