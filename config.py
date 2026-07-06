"""项目配置文件"""

# 数据路径
DATA_PATH = 'electric-car-sales.csv'

# 主要国家列表
MAJOR_COUNTRIES = ['China', 'United States', 'Germany', 'United Kingdom',
                   'France', 'Norway', 'South Korea', 'Netherlands', 'Japan']

# 区域列表
REGIONS = ['World', 'Europe', 'European Union (27)', 'Rest of World']

# 可视化配置
COLORS = {
    'China': '#e74c3c',
    'United States': '#3498db',
    'Germany': '#f39c12',
    'United Kingdom': '#2ecc71',
    'France': '#9b59b6',
    'Norway': '#1abc9c',
    'South Korea': '#34495e',
    'Netherlands': '#e67e22',
    'World': '#2196F3',
    'default': '#7f8c8d'
}

# 字体配置
FONT_CONFIG = {
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False
}