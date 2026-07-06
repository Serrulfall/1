"""
全球新能源汽车市场分析平台 - Streamlit 交互式仪表盘
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 颜色配置
COLORS = {
    'China': '#e74c3c',
    'United States': '#3498db',
    'Germany': '#f39c12',
    'United Kingdom': '#2ecc71',
    'France': '#9b59b6',
    'Norway': '#1abc9c',
    'South Korea': '#34495e',
    'Netherlands': '#e67e22',
    'default': '#7f8c8d'
}

# 加载数据
@st.cache_data
def load_data():
    df = pd.read_csv('electric-car-sales.csv')
    return df

df = load_data()
countries_only = df[~df['Entity'].isin(['World', 'Europe', 'European Union (27)', 'Rest of World'])]

# 侧边栏配置
st.sidebar.title('筛选条件')
years = sorted(df['Year'].unique())
year_start, year_end = st.sidebar.slider('年份范围', min(years), max(years), (2010, 2025))

all_countries = sorted(countries_only['Entity'].unique())
selected_countries = st.sidebar.multiselect('选择国家', all_countries, 
                                            ['China', 'United States', 'Germany'])

# 主页面
st.title('🚗 全球新能源汽车市场分析平台')
st.markdown('基于IEA数据，对2010-2025年63个国家/地区的电动车销量进行交互式分析')

# Tab布局
tab1, tab2, tab3, tab4 = st.tabs(['📊 全球趋势', '🏆 国家对比', '📈 销量预测', '🔍 数据洞察'])

# Tab 1: 全球趋势
with tab1:
    st.header('全球销量增长趋势')
    
    global_sales = countries_only.groupby('Year')['Electric cars sold'].sum()
    mask = (global_sales.index >= year_start) & (global_sales.index <= year_end)
    filtered_sales = global_sales[mask]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(filtered_sales.index, filtered_sales.values, marker='o', color='#2196F3', linewidth=2)
    ax.fill_between(filtered_sales.index, filtered_sales.values, alpha=0.1, color='#2196F3')
    ax.set_title(f'{year_start}-{year_end}全球新能源汽车销量增长趋势', fontsize=14, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('销量（辆）', fontsize=12)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    st.subheader('同比增长率')
    growth_rate = filtered_sales.pct_change() * 100
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#27ae60' if r >= 0 else '#e74c3c' for r in growth_rate.values[1:]]
    ax.bar(growth_rate.index[1:], growth_rate.values[1:], color=colors, alpha=0.8)
    ax.set_title('全球新能源汽车年度同比增长率', fontsize=14, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('同比增长率（%）', fontsize=12)
    st.pyplot(fig)

# Tab 2: 国家对比
with tab2:
    st.header('国家销量对比')
    
    if len(selected_countries) > 0:
        country_data = countries_only[countries_only['Entity'].isin(selected_countries)]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for country in selected_countries:
            country_sales = country_data[country_data['Entity'] == country]
            ax.plot(country_sales['Year'], country_sales['Electric cars sold'], 
                    marker='o', label=country, linewidth=2, 
                    color=COLORS.get(country, COLORS['default']))
        
        ax.set_title('各国新能源汽车销量对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('年份', fontsize=12)
        ax.set_ylabel('销量（辆）', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    st.subheader('2025年销量TOP10')
    top_2025 = countries_only[countries_only['Year'] == 2025].sort_values('Electric cars sold', ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [COLORS.get(c, COLORS['default']) for c in top_2025['Entity']]
    ax.bar(top_2025['Entity'], top_2025['Electric cars sold'], color=colors)
    ax.set_title('2025年新能源汽车销量TOP10国家', fontsize=14, fontweight='bold')
    ax.set_xlabel('国家', fontsize=12)
    ax.set_ylabel('销量（辆）', fontsize=12)
    plt.xticks(rotation=30, ha='right')
    st.pyplot(fig)

# Tab 3: 销量预测
with tab3:
    st.header('销量预测')
    
    model_type = st.selectbox('选择预测模型', ['线性回归', 'ARIMA'])
    forecast_years = st.slider('预测年数', 1, 10, 5)
    
    global_sales = countries_only.groupby('Year')['Electric cars sold'].sum()
    X = global_sales.index.values.reshape(-1, 1)
    y = global_sales.values
    
    if model_type == '线性回归':
        model = LinearRegression()
        model.fit(X, y)
        
        last_year = global_sales.index.max()
        future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
        predictions = model.predict(future_years.reshape(-1, 1))
        
        r_squared = model.score(X, y)
        st.info(f'模型R²得分: {r_squared:.4f}')
    
    else:  # ARIMA
        try:
            ts = pd.Series(y, index=pd.date_range(start=str(global_sales.index.min()), periods=len(global_sales), freq='Y'))
            arima_model = ARIMA(ts, order=(2, 1, 1))
            result = arima_model.fit()
            
            forecast = result.get_forecast(steps=forecast_years)
            predictions = forecast.predicted_mean.values
            
            last_year = global_sales.index.max()
            future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
            
            st.info(f'AIC: {result.aic:.2f} | BIC: {result.bic:.2f}')
        except Exception as e:
            st.error(f'ARIMA模型拟合失败: {e}')
            st.warning('回退到线性回归')
            model = LinearRegression()
            model.fit(X, y)
            last_year = global_sales.index.max()
            future_years = np.arange(last_year + 1, last_year + forecast_years + 1)
            predictions = model.predict(future_years.reshape(-1, 1))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(global_sales.index, global_sales.values, marker='o', color='#2196F3', linewidth=2, label='历史销量')
    ax.plot(future_years, predictions, marker='s', color='#e74c3c', linewidth=2, linestyle='--', label='预测销量')
    ax.set_title(f'全球新能源汽车销量预测（{model_type}）', fontsize=14, fontweight='bold')
    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('销量（辆）', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    st.subheader('预测结果')
    forecast_df = pd.DataFrame({
        '年份': future_years,
        '预测销量（辆）': predictions.astype(int),
        '预测销量（万辆）': (predictions / 10000).round(1)
    })
    st.dataframe(forecast_df)

# Tab 4: 数据洞察
with tab4:
    st.header('关键数据洞察')
    
    # 统计卡片
    col1, col2, col3 = st.columns(3)
    
    total_2025 = countries_only[countries_only['Year'] == 2025]['Electric cars sold'].sum()
    col1.metric('2025年全球销量', f'{total_2025/10000:.1f}万辆')
    
    cagr = ((total_2025 / countries_only[countries_only['Year'] == 2010]['Electric cars sold'].sum()) ** (1/15) - 1) * 100
    col2.metric('2010-2025年CAGR', f'{cagr:.1f}%')
    
    china_share = countries_only[(countries_only['Year'] == 2025) & (countries_only['Entity'] == 'China')]['Electric cars sold'].values[0] / total_2025 * 100
    col3.metric('中国市场份额', f'{china_share:.1f}%')
    
    # 增长阶段分析
    st.subheader('增长阶段分析')
    global_sales = countries_only.groupby('Year')['Electric cars sold'].sum()
    growth_rates = global_sales.pct_change() * 100
    
    phases = []
    for year in growth_rates.index[1:]:
        rate = growth_rates[year]
        if rate > 100:
            phase = '🔥 爆发增长期'
        elif rate > 50:
            phase = '🚀 高速增长期'
        elif rate > 20:
            phase = '📈 稳健增长期'
        elif rate > 0:
            phase = '🐢 缓慢增长期'
        else:
            phase = '📉 衰退期'
        phases.append({'年份': year, '增长率': f'{rate:.1f}%', '阶段': phase})
    
    st.dataframe(pd.DataFrame(phases))
    
    # 相关性分析
    st.subheader('主要国家销量相关性')
    major_countries = ['China', 'United States', 'Germany', 'United Kingdom', 'France', 'Norway']
    pivot_data = countries_only[countries_only['Entity'].isin(major_countries)].pivot(
        index='Year', columns='Entity', values='Electric cars sold').fillna(0)
    corr_matrix = pivot_data.corr()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_matrix, cmap='coolwarm')
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45)
    ax.set_yticks(range(len(corr_matrix.index)))
    ax.set_yticklabels(corr_matrix.index)
    
    for i in range(len(corr_matrix.index)):
        for j in range(len(corr_matrix.columns)):
            ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}', ha='center', va='center', fontsize=8)
    
    plt.colorbar(im, ax=ax, label='相关系数')
    plt.title('主要国家销量相关性矩阵', fontsize=14, fontweight='bold')
    st.pyplot(fig)

# 页脚
st.markdown('---')
st.markdown('数据来源：IEA Global EV Outlook 2025 | 分析平台：Streamlit')
