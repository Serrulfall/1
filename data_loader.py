"""数据加载模块"""

import pandas as pd
from config import DATA_PATH, REGIONS


def load_data():
    """加载原始数据"""
    df = pd.read_csv(DATA_PATH)
    print(f"数据规模：{df.shape[0]}行 × {df.shape[1]}列")
    print(f"覆盖范围：{df['Entity'].nunique()}个实体，{df['Year'].min()}-{df['Year'].max()}年")
    return df


def get_countries_only(df):
    """获取仅国家数据（排除区域汇总）"""
    return df[~df['Entity'].isin(REGIONS)]


def get_regions_only(df):
    """获取区域汇总数据"""
    return df[df['Entity'].isin(REGIONS)]


def get_global_sales(df):
    """计算全球年度销量"""
    return df.groupby('Year')['Electric cars sold'].sum()


def get_country_sales(df, country):
    """获取指定国家销量"""
    return df[df['Entity'] == country].set_index('Year')['Electric cars sold']