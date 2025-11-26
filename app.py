import streamlit as st
import pandas as pd
from prophet import Prophet
import numpy as np
import warnings
from datetime import timedelta
import os

# --- 0. 页面配置 ---
st.set_page_config(
    page_title="销量预测Agent", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# 忽略 Prophet 模型的输出警告
warnings.filterwarnings('ignore')

# --- 1. 配置常量 ---
LEAD_TIME_DAYS = 60         
SAFETY_STOCK_WEEKS = 2      
SAFETY_STOCK_DAYS = SAFETY_STOCK_WEEKS * 7
REQUIRED_INVENTORY_DAYS = LEAD_TIME_DAYS + SAFETY_STOCK_DAYS
REORDER_THRESHOLD_DAYS = 70 
PREDICT_DAYS = 30           

# 内部知识库路径 (请确保该文件在项目根目录)
INTERNAL_HOLIDAYS_PATH = '重要日期表.xlsx' 

# --- 2. 数据加载与清洗函数 ---

def load_and_clean_data(sales_file, holidays_path):
    """
    sales_file: 用户上传的文件对象
    holidays_path: 本地路径
    """
    # 2.1 加载节日数据
    if not os.path.exists(holidays_path):
        st.error(f"⚠️ 系统错误：找不到内部文件 `{holidays_path}`。请确保文件已上传到 GitHub 或本地目录。")
        return None, None

    try:
        # 尝试读取 Excel，失败则尝试 CSV
        if holidays_path.endswith('.csv'):
             df_holidays = pd.read_csv(holidays_path)
        else:
             df_holidays = pd.read_excel(holidays_path)
    except Exception as e:
        st.error(f"节日表读取失败: {e}")
        return None, None

    # 2.2 加载销量数据
    try:
        if sales_file.name.endswith('.csv'):
            df_sales = pd.read_csv(sales_file)
        else:
            df_sales = pd.read_excel(sales_file)
            
        # 关键修正：强制转换日期格式并排序
        df_sales['时间'] = pd.to_datetime(df_sales['时间'])
        df_sales = df_sales.sort_values(by='时间') # 🚨 必须排序，否则最新库存会取错
        
        df_sales = df_sales.rename(columns={'时间': 'ds', '销量': 'y'})
        df_sales['y'] = pd.to_numeric(df_sales['y'], errors='coerce').fillna(0)
        
    except Exception as e:
        st.error(f"销量表读取失败: {e}。请确保包含列：'时间', '销量', 'ASIN', '可用库存'")
        return None, None
    
    # 2.3 清洗节假日数据
    # 简单的列名归一化
    if len(df_holidays.columns) >= 3:
        df_holidays.rename(columns={
            df_holidays.columns[0]: '时间', 
            df_holidays.columns[1]: 'holiday', 
            df_holidays.columns[2]: '日期范围'
        }, inplace=True)

    holiday_rows = []
    for index, row in df_holidays.iterrows():
        try:
            range_str = str(row['日期范围']).strip()
            # 简单解析 YYYYMMDD-YYYYMMDD
            if '-' in range_str:
                parts = range_str.split('-')
                if len(parts) == 2:
                    start_date = pd.to_datetime(parts[0], format='%Y%m%d')
                    end_date = pd.to_datetime(parts[1], format='%Y%m%d')
                    
                    current_date = start_date
                    while current_date <= end_date:
                        holiday_rows.append({'ds': current_date, 'holiday': row['holiday']})
                        current_date += timedelta(days=1)
        except Exception:
            continue
            
    df_holidays_expanded = pd.DataFrame(holiday_rows)
    return df_sales, df_holidays_expanded

# --- 3. ASIN 单独处理函数 (算法优化核心) ---

def process_single_asin(df_asin, df_holidays):
    
    asin_name = df_asin['ASIN'].iloc[0]
    title = df_asin['标题'].iloc[0] if '标题' in df_asin.columns else asin_name
    
    # 🚨 关键修正：确保取到的是时间轴上最后一条记录的库存
    df_asin = df_asin.sort_values(by='ds') 
    latest_inventory = df_asin['可用库存'].iloc[-1]
    last_record_date = df_asin['ds'].max()
    
    # 数据聚合 (按天求和，处理同一天多条记录的情况)
    df_model = df_asin.groupby('ds')['y'].sum().reset_index()
    
    # 填充日期断点 (Prophet 需要连续时间轴，缺失值填0)
    date_range = pd.date_range(start=df_model['ds'].min(), end=last_record_date, freq='D')
    df_model = df_model.set_index('ds').reindex(date_range).fillna(0).rename_axis('ds').reset_index()

    # --- 3.1 模型调优配置 ---
    # 使用 multiplicative (乘法) 模式通常更适合电商销量（波动随总量变大）
    # 移除 monthly seasonality，避免数据量少时过拟合
    model = Prophet(
        weekly_seasonality=True,
        daily_seasonality=False,
        yearly_seasonality=True if len(df_model) > 365 else False, # 只有数据够多才开年度周期
        seasonality_mode='multiplicative', 
        changepoint_prior_scale=0.05 # 降低灵敏度，防止把噪音当趋势
    )
    
    if not df_holidays.empty:
        model.holidays = df_holidays
        
    model.fit(df_model)

    # --- 3.2 预测 ---
    future = model.make_future_dataframe(periods=PREDICT_DAYS)
    forecast = model.predict(future)
    
    # 提取未来 30 天
    df_future_sales = forecast[forecast['ds'] > last_record_date][['ds', 'yhat']].copy()
    df_future_sales.rename(columns={'ds': '日期', 'yhat': '预测销量'}, inplace=True)
    
    # 修正负数预测 (销量不能为负)
    df_future_sales['预测销量'] = df_future_sales['预测销量'].apply(lambda x: max(0, round(x)))

    # --- 3.3 计算指标 ---
    predicted_total_sales = df_future_sales['预测销量'].sum()
    predicted_adt = predicted_total_sales / PREDICT_DAYS
    
    # DOH 计算 (防止除以0)
    if predicted_adt < 0.1:
        doh = 9999 # 销量极低，库存充足
    else:
        doh = latest_inventory / predicted_adt
    
    # 补货建议
    status = ""
    suggested_reorder_qty = 0
    
    if doh <= REORDER_THRESHOLD_DAYS:
        status = f"🚨 紧急补货 (DOH: {int(doh)}天)"
        # 目标库存 = 日均销量 * (采购周期 + 安全库存)
        target_inventory = predicted_adt * REQUIRED_INVENTORY_DAYS
        suggested_reorder_qty = max(0, int(target_inventory - latest_inventory))
    else:
        status = f"✅ 库存健康 (DOH: {int(doh)}天)"

    # 结果包
    result = {
        "ASIN": asin_name,
        "标题": title,
        "最新库存": int(latest_inventory),
        "预测日均销量": round(predicted_adt, 2),
        "DOH": int(doh),
        "预警状态": status,
        "建议补货量": suggested_reorder_qty
    }
    
    return result, df_future_sales

# --- 4. 主界面逻辑 ---

def main():
    st.title("📊 销量预测与补货监控 Agent")
    
    # 侧边栏
    with st.sidebar:
        st.header("1. 上传数据")
        sales_file = st.file_uploader("上传【销量统计】(Excel/CSV)", type=['xlsx', 'xls', 'csv'])
        
        st.info(f"📚 内部知识库：`{INTERNAL_HOLIDAYS_PATH}` (节日表已内置)")
        
        run_btn = st.button("🚀 开始分析", type="primary")

    # 主区域
    if run_btn and sales_file:
        df_sales, df_holidays = load_and_clean_data(sales_file, INTERNAL_HOLIDAYS_PATH)
        
        if df_sales is not None:
            all_asins = df_sales['ASIN'].unique()
            st.write(f"🔍 检测到 **{len(all_asins)}** 个 SKU，正在进行时序建模...")
            
            # 进度条
            progress_bar = st.progress(0)
            report_list = []
            all_daily_forecasts = []  # 存储所有ASIN的每日预测
            
            # 批量处理
            for i, asin in enumerate(all_asins):
                # 过滤当前ASIN数据
                df_asin = df_sales[df_sales['ASIN'] == asin].copy()
                
                # 数据量检查
                if len(df_asin) < 14: # 至少2周数据才预测
                    st.warning(f"ASIN {asin} 数据过少，跳过预测。")
                    continue
                    
                try:
                    res, df_future = process_single_asin(df_asin, df_holidays)
                    report_list.append(res)
                    
                    # 保存每日预测数据
                    df_daily = df_future.copy()
                    df_daily['ASIN'] = asin
                    df_daily['日期'] = df_daily['日期'].dt.strftime('%Y-%m-%d')
                    all_daily_forecasts.append(df_daily)
                    
                    # --- 单个ASIN的可视化展示 ---
                    with st.expander(f"{res['预警状态']} - {asin}", expanded=(res['建议补货量'] > 0)):
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("最新库存", res['最新库存'])
                        c2.metric("未来30天总销", int(res['预测日均销量'] * 30))
                        c3.metric("DOH (可售天数)", f"{res['DOH']} 天")
                        c4.metric("建议补货", f"{res['建议补货量']} 件", help="基于60天采购周期+14天安全库存")
                        
                        st.subheader("📈 未来 30 天销量趋势预测")
                        # 绘制折线图
                        chart_data = df_future.copy()
                        chart_data = chart_data.set_index('日期')
                        st.line_chart(chart_data)
                        
                        st.subheader("📅 每日预测详情")
                        # 格式化日期并显示
                        df_show = df_future.copy()
                        df_show['日期'] = df_show['日期'].dt.strftime('%Y-%m-%d')
                        st.dataframe(df_show, use_container_width=True, hide_index=True)
                        
                except Exception as e:
                    st.error(f"ASIN {asin} 建模失败: {e}")
                
                progress_bar.progress((i + 1) / len(all_asins))
            
            # --- 最终汇总表 ---
            if report_list:
                st.divider()
                st.header("📑 补货决策总览表")
                summary_df = pd.DataFrame(report_list)
                
                # 样式高亮：DOH < 70 的标红
                def highlight_urgent(val):
                    color = 'red' if '紧急' in str(val) else 'green'
                    return f'color: {color}; font-weight: bold'

                st.dataframe(
                    summary_df.style.applymap(highlight_urgent, subset=['预警状态']),
                    use_container_width=True,
                    hide_index=True
                )
                
                # --- 新增：完整数据汇总表（含每日预测） ---
                st.divider()
                st.header("📊 完整预测数据表（含未来30天每日销量）")
                
                if all_daily_forecasts:
                    # 合并所有预测数据，透视为宽表格式
                    df_all_daily = pd.concat(all_daily_forecasts, ignore_index=True)
                    pivot_df = df_all_daily.pivot(index='ASIN', columns='日期', values='预测销量')
                    pivot_df = pivot_df.reset_index()
                    
                    # 将汇总指标与每日预测合并
                    final_df = summary_df.merge(pivot_df, on='ASIN', how='left')
                    
                    # 调整列顺序：基础信息在前，每日预测在后
                    base_cols = ['ASIN', '标题', '最新库存', '预测日均销量', 'DOH', '预警状态', '建议补货量']
                    date_cols = [col for col in final_df.columns if col not in base_cols]
                    final_df = final_df[base_cols + sorted(date_cols)]
                    
                    st.dataframe(final_df, use_container_width=True, hide_index=True)
                    
                    # 提供下载按钮
                    csv = final_df.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="📥 下载完整预测数据表 (CSV)",
                        data=csv,
                        file_name="销量预测完整数据.csv",
                        mime="text/csv"
                    )
                    
            else:
                st.warning("没有生成有效的预测报告，请检查数据源。")

    elif run_btn and not sales_file:
        st.warning("请先上传销量统计表！")

if __name__ == "__main__":
    main()