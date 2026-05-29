"""
电商用户行为分析看板
功能：加载百万级用户行为数据，计算核心业务指标，生成交互式可视化看板
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# 1. 数据加载与预处理
def load_and_preprocess(filepath='./data/UserBehavior.csv', nrows=1000000):
    """
    加载原始数据并执行清洗、特征工程
    :param filepath:    CSV文件路径
    :param nrows:       读取行数
    :return:            df: 预处理后的DataFrame
    """
    # 1.1 加载数据
    try:
        df = pd.read_csv(filepath, nrows=nrows, names=['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp'])
        print(f'数据加载完成，共{len(df)}行数据')
    except FileNotFoundError:
        print(f"错误：未找到文件 {filepath}，请检查路径")
        return None

    # 1.2 删除包含空值的行
    if df.isnull().sum().sum() > 0:
        df = df.dropna()
        print("已删除缺失值行")

    # 1.3 转换时间戳
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df['date'] = df['datetime'].dt.date
    df['hour'] = df['datetime'].dt.hour
    df['weekday'] = df['datetime'].dt.weekday

    # 1.4 过滤异常时间：数据集官方时间范围为2017-11-25 至 2017-12-03
    df = df[(df['datetime'] >= '2017-11-25') & (df['datetime'] <= '2017-12-03')]

    # 1.5 保存清洗后的数据（便于后续快速读取）
    df.to_csv('./data/UserBehavior_cleaned.csv', index=False)
    print("清洗后数据已保存为 UserBehavior_cleaned.csv")
    return df

# 2.核心指标计算
def calculate_metrics(df):
    """
     基于清洗后的DataFrame计算业务核心指标
    :param df:      预处理后的DataFrame
    :return:        字典，包含所有关键指标
    """
    if df is None or df.empty:
        print("数据为空，请检查数据加载和预处理步骤")
        return None

    # 2.1 流量基础指标
    pv = df.shape[0]        # 总访问量 (Page View)
    uv = df['user_id'].nunique()        # 独立访客数 (Unique Visitor)
    avg_pv_per_user = pv / uv if uv > 0 else 0  # 人均访问次数（粘性指标）

    # 2.2 行为数量统计
    behavior_counts = df['behavior_type'].value_counts()
    click = behavior_counts.get('pv', 0)      # 点击次数
    cart = behavior_counts.get('cart', 0)     # 加购次数
    fav = behavior_counts.get('fav', 0)       # 收藏次数
    buy = behavior_counts.get('buy', 0)       # 购买次数

    # 2.3 转化率计算
    click_to_cart = cart / click  # 点击-加购转化率
    cart_to_buy = buy / cart  # 加购-购买转化率
    overall_conversion = buy / click  # 整体转化率

    # 2.4 每日指标
    daily_pv = df.groupby('date')['behavior_type'].count()
    daily_uv = df.groupby('date')['user_id'].nunique()
    daily_buy = df[df['behavior_type'] == 'buy'].groupby('date')['behavior_type'].count()

    # 2.5 时段指标
    hourly_pv = df.groupby('hour')['behavior_type'].count()
    hourly_buy = df[df['behavior_type'] == 'buy'].groupby('hour')['behavior_type'].count()

    # 2.6 留存率指标（以第一日为基准, 计算次日留存）
    first_date = df['date'].min()
    second_date = first_date + pd.Timedelta(days=1)
    first_day_users = set(df[df['date'] == first_date]['user_id'])
    second_day_users = set(df[df['date'] == second_date]['user_id'])
    retention_rate_1d = len(first_day_users & second_day_users) / len(first_day_users) if len(first_day_users) > 0 else 0

    # 打包返回所有指标
    metrics = {
        'pv': pv, 'uv': uv, 'avg_pv_per_user': avg_pv_per_user,
        'click': click, 'cart': cart, 'fav': fav, 'buy': buy,
        'click_to_cart': click_to_cart, 'cart_to_buy': cart_to_buy, 'overall_conversion': overall_conversion,
        'daily_pv': daily_pv, 'daily_uv': daily_uv, 'daily_buy': daily_buy,
        'hourly_pv': hourly_pv, 'hourly_buy': hourly_buy,
        'retention_rate_1d': retention_rate_1d
    }
    # 打印关键指标，方便调试
    print("\n========== 核心指标 ==========")
    print(f"总PV: {pv}, 总UV: {uv}, 人均PV: {avg_pv_per_user:.2f}")
    print(f"点击量: {click}, 加购量: {cart}, 收藏量: {fav}, 购买量: {buy}")
    print(f"点击→加购转化率: {click_to_cart:.4f}")
    print(f"加购→购买转化率: {cart_to_buy:.4f}")
    print(f"整体转化率(点击→购买): {overall_conversion:.4f}")
    print(f"次日留存率: {retention_rate_1d:.4f}")
    print("==============================\n")
    return metrics

# 3.交互式看板生成
def create_dashboard(df, metrics):
    """
    使用Plotly创建包含6个子图的交互式看板，并保存为HTML文件
    :param df:      预处理后的DataFrame
    :param metrics:     核心指标字典
    :return:        None
    """

    # 提取用于绘图的数据
    daily_pv = metrics['daily_pv']
    daily_uv = metrics['daily_uv']
    daily_buy = metrics['daily_buy']
    hourly_pv = metrics['hourly_pv']
    hourly_buy = metrics['hourly_buy']
    click = metrics['click']
    cart = metrics['cart']
    buy = metrics['buy']

    # 创建子图布局：3行2列，并指定副y轴用于PV/UV双轴图
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            '每日PV和UV趋势', '每日购买量趋势',
            '用户行为分布', '时段PV分布',
            '时段购买量分布', '核心转化漏斗'
        ),
        specs=[
            [{"secondary_y": True}, {}],  # 第一行第一列启用双y轴
            [{"type": "domain"}, {}],
            [{}, {}]
        ]
    )
    # 图1：每日PV和UV趋势（双轴）
    fig.add_trace(
        go.Scatter(x=daily_pv.index, y=daily_pv.values, name='PV', line=dict(color='blue', width=2), mode='lines+ markers'),
        row=1, col=1, secondary_y=False
    )
    fig.add_trace(
        go.Scatter(x=daily_uv.index, y=daily_uv.values, name='UV',line=dict(color='red', width=2), mode='lines+markers'),
        row=1, col=1, secondary_y=True
    )
    fig.update_yaxes(title_text="PV量", secondary_y=False, row=1, col=1)
    fig.update_yaxes(title_text="UV量", secondary_y=True, row=1, col=1)

    # 图2：每日购买量趋势（柱状图）
    fig.add_trace(
        go.Bar(x=daily_buy.index, y=daily_buy.values, name='购买量',marker_color='green', opacity=0.7),
        row=1, col=2
    )

    # 图3：用户行为分布（环形饼图，展示四种行为的占比）
    fig.add_trace(
        go.Pie(labels=['点击', '加购', '收藏', '购买'],
               values=[click, cart, metrics['fav'], buy],
               hole=0.3,  # 环形效果
               name='行为分布',
               marker=dict(colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])),
        row=2, col=1
    )

    # 图4：时段PV分布（24小时柱状图）
    fig.add_trace(
        go.Bar(x=hourly_pv.index, y=hourly_pv.values, name='PV', marker_color='orange', opacity=0.8),
        row=2, col=2
    )
    fig.update_xaxes(title_text="小时", row=2, col=2)

    # 图5：时段购买量分布（24小时柱状图）
    fig.add_trace(
        go.Bar(x=hourly_buy.index, y=hourly_buy.values, name='购买量', marker_color='purple', opacity=0.8),
        row=3, col=1
    )
    fig.update_xaxes(title_text="小时", row=3, col=1)

    # 图6：转化漏斗（点击 → 加购 → 购买）
    fig.add_trace(
        go.Funnel(
            y=['点击', '加购', '购买'],
            x=[click, cart, buy],
            textinfo='value+percent initial',  # 显示数值和相对于初始值的百分比
            name='转化漏斗',
            marker=dict(color=['#1f77b4', '#ff7f0e', '#d62728'])
        ),
        row=3, col=2
    )

    # 全局布局调整：标题、尺寸、图例
    fig.update_layout(
        title={
            'text': '电商用户行为分析看板',
            'x': 0.5,  # 标题居中
            'font': {'size': 24}
        },
        height=1200,
        width=1400,
        showlegend=True,
        template='plotly_white'
    )
    # 保存为HTML文件，可在浏览器中交互查看
    fig.write_html('user_behavior_dashboard.html')
    print("看板已成功生成：user_behavior_dashboard.html")

if __name__ == '__main__':
    df = load_and_preprocess(nrows=1000000)

    if df is not None:
        metrics = calculate_metrics(df)

        create_dashboard(df, metrics)
    else:
        print("数据加载失败，请检查文件路径或格式。")