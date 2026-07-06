"""
全球新能源汽车市场数据分析 - 完整版
包含基础分析、预测分析、相关性分析等12个维度
"""

from data_loader import load_data, get_countries_only, get_global_sales, get_regions_only
from analysis.basic_analysis import (calculate_growth_rates, calculate_market_share,
                                      compare_region_sales, calculate_cagr, analyze_sales_distribution)
from analysis.predictive_analysis import (predict_with_linear_regression, 
                                           analyze_growth_phases, predict_country_sales)
from visualization.plots import (plot_global_trend, plot_top_countries, plot_stackplot,
                                  plot_growth_rate, plot_heatmap, plot_region_comparison,
                                  plot_market_share, plot_prediction, plot_growth_phases,
                                  plot_cagr_comparison, plot_correlation_heatmap,
                                  plot_annual_vs_cumulative)
from config import MAJOR_COUNTRIES


def main():
    print("=" * 60)
    print("全球新能源汽车市场数据分析 - 完整版")
    print("=" * 60)
    
    # 1. 加载数据
    df = load_data()
    countries_only = get_countries_only(df)
    global_sales = get_global_sales(countries_only)
    
    # 2. 基础可视化（原图1-5）
    print("\n--- 基础可视化分析 ---")
    plot_global_trend(global_sales)
    plot_top_countries(countries_only, year=2025, n=10)
    plot_stackplot(countries_only, MAJOR_COUNTRIES[:4])
    growth_rate = calculate_growth_rates(global_sales)
    plot_growth_rate(growth_rate)
    plot_heatmap(countries_only, MAJOR_COUNTRIES[:8])
    
    # 3. 区域市场分析
    print("\n--- 区域市场分析 ---")
    region_data = compare_region_sales(df)
    plot_region_comparison(region_data)
    
    # 4. 市场份额分析
    print("\n--- 市场份额分析 ---")
    market_share_2025 = calculate_market_share(countries_only, 2025)
    plot_market_share(market_share_2025, year=2025, n=8)
    
    # 5. 销量预测
    print("\n--- 销量预测分析 ---")
    forecast_df, _ = predict_with_linear_regression(global_sales, forecast_years=5)
    plot_prediction(global_sales, forecast_df, country='全球')
    
    # 6. 增长阶段分析
    print("\n--- 增长阶段分析 ---")
    phases_df = analyze_growth_phases(global_sales)
    plot_growth_phases(phases_df)
    
    # 7. CAGR对比分析
    print("\n--- CAGR对比分析 ---")
    plot_cagr_comparison(countries_only, MAJOR_COUNTRIES, start_year=2015, end_year=2025)
    
    # 8. 国家间相关性分析
    print("\n--- 相关性分析 ---")
    plot_correlation_heatmap(countries_only, MAJOR_COUNTRIES[:6])
    
    # 9. 年度vs累计销量分析
    print("\n--- 年度vs累计销量 ---")
    plot_annual_vs_cumulative(global_sales)
    
    # 输出关键统计信息
    print("\n" + "=" * 60)
    print("关键统计指标")
    print("=" * 60)
    
    # CAGR计算
    cagr_10_25 = calculate_cagr(global_sales, 2010, 2025)
    print(f"\n2010-2025年全球复合年增长率(CAGR): {cagr_10_25:.1f}%")
    
    # 2025年TOP3市场份额
    top3 = market_share_2025.head(3)
    print("\n2025年全球市场份额TOP3:")
    for _, row in top3.iterrows():
        print(f"  {row['Entity']}: {row['Market Share (%)']:.1f}%")
    
    # 2025年销量分布统计
    dist_stats = analyze_sales_distribution(countries_only, 2025)
    print("\n2025年各国销量分布特征:")
    for key, val in dist_stats.items():
        if isinstance(val, (int, float)):
            print(f"  {key}: {val:.2f}")
    
    # 预测结果
    print("\n2026-2030年全球销量预测:")
    for year, row in forecast_df.iterrows():
        print(f"  {year}: {row['Predicted Sales']:,}辆")
    
    print("\n" + "=" * 60)
    print("全部完成！共生成12张分析图")
    print("=" * 60)


if __name__ == "__main__":
    main()