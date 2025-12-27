import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from pytrends.request import TrendReq
import pageviewapi
import time
import requests
from bs4 import BeautifulSoup
from io import StringIO
from datetime import datetime
import os 
from pathlib import Path

# ================= 1. 游戏配置区 =================
CONFIG = {
    "GAME_NAME": "Persona 5 Royal",     # 搜索词：游戏名
    "CULTURE_KEYWORD": "Shibuya",       # 关键对照：游戏中的核心地标（现实文旅转化）
    "WIKI_ARTICLE": "Shibuya",          # 关键深度：看玩家是否去查阅“涩谷”这个现实行政区的资料
    "STEAM_APP_ID": "1687950",          # Steam App ID (Persona 5 Royal)
    "RELEASE_DATE": "2022-10-21",        # 注意：这是Steam版的发售日，而非PS4版(2016)
   "CSV_FILENAME": "advanced_analysis_data.csv"
}

# 通用请求头
REQUEST_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# ================= 2. 数据获取模块 (保持不变) =================

def get_data(config):
    print(f">>> 开始分析: {config['GAME_NAME']}")
    
    release = pd.to_datetime(config['RELEASE_DATE'])
    start = release - pd.DateOffset(months=6)
    end = release + pd.DateOffset(months=6)
    if end > pd.Timestamp.now(): end = pd.Timestamp.now()
    timeframe = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"
    
    # --- A. Google Trends ---
    print("1. 获取 Google Trends (游戏 vs 文化)...")
    try:
        pytrends = TrendReq(hl='en-US', tz=360, timeout=30) 
        keywords = [config['GAME_NAME'], config['CULTURE_KEYWORD']]
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe)
        df_trends = pytrends.interest_over_time().drop(columns=['isPartial'], errors='ignore')
    except Exception as e:
        print(f"Trends Error: {e}")
        df_trends = pd.DataFrame()

    # --- B. Wikipedia Views ---
    print(f"2. 获取 Wiki 流量: {config['WIKI_ARTICLE']}...")
    try:
        s_str, e_str = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
        wiki_data = pageviewapi.per_article('en.wikipedia', config['WIKI_ARTICLE'], 
                                             s_str, e_str, access='all-access', agent='user', granularity='daily')
        df_wiki = pd.DataFrame(wiki_data['items'])
        df_wiki['timestamp'] = pd.to_datetime(df_wiki['timestamp'], format='%Y%m%d%H')
        df_wiki = df_wiki.set_index('timestamp')[['views']].rename(columns={'views': 'Wiki_Views'}) 
    except Exception as e:
        print(f"Wiki Views Error: {e}")
        df_wiki = pd.DataFrame()

    # --- C. Steam Data ---
    print(f"3. 获取 Steam 在线人数...")
    try:
        url = f"https://steamcharts.com/app/{config['STEAM_APP_ID']}"
        resp = requests.get(url, headers=REQUEST_HEADERS)
        df_steam = pd.read_html(StringIO(str(BeautifulSoup(resp.text, 'html.parser').find('table'))))[0]
        df_steam = df_steam[df_steam['Month'] != 'Last 30 Days']
        df_steam['date'] = pd.to_datetime(df_steam['Month'], format='%B %Y') 
        df_steam = df_steam.set_index('date').sort_index()[['Avg. Players']].rename(columns={'Avg. Players': 'Steam_Players'})
        df_steam = df_steam.resample('D').ffill()
    except Exception as e:
        print(f"Steam Data Error: {e}")
        df_steam = pd.DataFrame()

    # --- 聚合 ---
    idx = pd.date_range(start, end)
    df = pd.DataFrame(index=idx)
    df = pd.concat([df, df_trends, df_wiki, df_steam], axis=1).fillna(0)
    
    # Resample (2 Month End)
    df_resampled = df.resample('2ME').mean()
    df_resampled.index = df_resampled.index - pd.DateOffset(months=1)
    
    return df_resampled

# ================= 3. 核心改进：分离式可视化 =================

def human_format(num, pos):
    """ 将数字转换为 K (千) 或 M (百万) """
    if abs(num) >= 1e6: return f'{num*1e-6:.1f}M'
    if abs(num) >= 1e3: return f'{num*1e-3:.0f}K'
    return f'{int(num)}'

def visualize_separated(df, config):
    """ 
    修改说明：
    不再使用 subplots(3,1)，而是分别为每个指标创建一个独立的 figure。
    这样会弹出 3 个窗口，并分别保存为 3 张图片。
    """
    sns.set_style("whitegrid")
    
    # 获取当前路径用于保存图片
    save_dir = Path(os.getcwd())
    release_date = pd.to_datetime(config['RELEASE_DATE'])
    
    # ================= 图 1: Google Trends (游戏 vs 文化) =================
    fig1, ax1 = plt.subplots(figsize=(10, 6)) # 创建独立画布 1
    
    game_col = config['GAME_NAME']
    culture_col = config['CULTURE_KEYWORD']
    
    if game_col in df.columns and not df[game_col].empty:
        ax1.plot(df.index, df[game_col], label=f"Game: {game_col}", color='#1f77b4', linewidth=3)
    
    if culture_col in df.columns and not df[culture_col].empty:
        ax1.plot(df.index, df[culture_col], label=f"Culture: {culture_col}", color='#ff7f0e', linestyle='--', linewidth=2.5)
    
    # 辅助线
    ax1.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')
    
    # 装饰
    ax1.set_title(f"Chart A: Cultural Correlation (Google Search)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Search Index (0-100)", fontsize=12)
    ax1.set_xlabel("Timeline", fontsize=12)
    ax1.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    
    # 保存与展示
    img_path1 = save_dir / "Chart_A_Google_Trends.png"
    plt.savefig(img_path1, dpi=300)
    print(f"图表 A 已保存: {img_path1}")

    # ================= 图 2: Wikipedia Views (深度学习) =================
    fig2, ax2 = plt.subplots(figsize=(10, 6)) # 创建独立画布 2
    
    wiki_col = 'Wiki_Views'
    if wiki_col in df.columns and not df[wiki_col].empty:
        ax2.bar(df.index, df[wiki_col], width=20, color='#2ca02c', alpha=0.7, label=f"Wiki: {config['WIKI_ARTICLE']}")
    
    # 辅助线
    ax2.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')
    
    # 装饰
    ax2.set_title(f"Chart B: Deep Interest (Wikipedia Views)", fontsize=14, fontweight='bold')
    ax2.yaxis.set_major_formatter(FuncFormatter(human_format))
    ax2.set_ylabel("Monthly Views (Real Count)", fontsize=12)
    ax2.set_xlabel("Timeline", fontsize=12)
    ax2.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    
    # 保存与展示
    img_path2 = save_dir / "Chart_B_Wiki_Views.png"
    plt.savefig(img_path2, dpi=300)
    print(f"图表 B 已保存: {img_path2}")

    # ================= 图 3: Steam Players (核心玩家) =================
    fig3, ax3 = plt.subplots(figsize=(10, 6)) # 创建独立画布 3
    
    steam_col = 'Steam_Players'
    if steam_col in df.columns and not df[steam_col].empty:
        ax3.plot(df.index, df[steam_col], color='#d62728', marker='o', linewidth=2, label="Avg. Concurrent Players")
        
        # 标注峰值
        max_val = df[steam_col].max()
        if max_val > 0:
            max_date = df[steam_col].idxmax()
            annotate_y = max_val + (df[steam_col].max() * 0.1) 
            ax3.annotate(f'Peak: {human_format(max_val,0)}', xy=(max_date, max_val), xytext=(max_date, annotate_y),
                          arrowprops=dict(facecolor='black', shrink=0.05, width=1))

    # 辅助线
    ax3.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')

    # 装饰
    ax3.set_title(f"Chart C: Core Engagement (Steam Players)", fontsize=14, fontweight='bold')
    ax3.yaxis.set_major_formatter(FuncFormatter(human_format))
    ax3.set_ylabel("Avg. Players", fontsize=12)
    ax3.set_xlabel("Timeline", fontsize=12)
    ax3.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    
    # 保存与展示
    img_path3 = save_dir / "Chart_C_Steam_Players.png"
    plt.savefig(img_path3, dpi=300)
    print(f"图表 C 已保存: {img_path3}")

    # 最后统一弹出所有窗口
    print(">>> 正在显示所有图表...")
    plt.show()

# ================= 运行 =================
if __name__ == "__main__":
    # 1. 获取数据
    data = get_data(CONFIG)
    
    # 2. 保存 CSV
    csv_filename = CONFIG['CSV_FILENAME']
    data.to_csv(csv_filename)
    full_csv_path = Path(os.getcwd()) / csv_filename
    
    print("\n" + "="*40)
    print(f"数据处理完毕。")
    print(f"CSV 文件保存路径: {full_csv_path}")
    print("="*40)
    print(data) 
    
    # 3. 分离式可视化 (弹出3个窗口并自动保存图片)
    visualize_separated(data, CONFIG)
