import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MaxNLocator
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
    "GAME_NAME": "Where Winds Meet", 
    
    # 核心策略：验证对“五代十国”历史的好奇心
    "CULTURE_KEYWORD": "Five Dynasties and Ten Kingdoms", 
    "WIKI_ARTICLE": "Five_Dynasties_and_Ten_Kingdoms_period", 
    
    "STEAM_APP_ID": "2115960",   
    
    # 【请务必修改为您关注的日期】
    # 例如：首次测试日，或者最近的某个宣传大节点
    "RELEASE_DATE": "2024-07-26", 
    
    "CSV_FILENAME": "where_winds_meet_daily_full.csv"
}

# 通用请求头
REQUEST_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# ================= 2. 数据获取模块 (日度版) =================

def get_data(config):
    print(f">>> 开始微观分析 (Daily Mode): {config['GAME_NAME']}")
    
    release = pd.to_datetime(config['RELEASE_DATE'])
    start = release - pd.DateOffset(days=30)
    end = release + pd.DateOffset(days=45)
    
    if end > pd.Timestamp.now(): 
        end = pd.Timestamp.now() - pd.DateOffset(days=1)
        
    timeframe = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"
    print(f"--- 观测区间: {timeframe} ---")
    
    pytrends = TrendReq(hl='en-US', tz=360, timeout=30) 
    
    # --- A. Google Trends (Daily) ---
    print("1. 获取 Google Web Search (Daily)...")
    try:
        keywords = [config['GAME_NAME'], config['CULTURE_KEYWORD']]
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe, gprop='')
        df_trends = pytrends.interest_over_time().drop(columns=['isPartial'], errors='ignore')
    except Exception as e:
        print(f"Trends Error: {e}")
        df_trends = pd.DataFrame()

    time.sleep(1)

    # --- B. Wikipedia Views (Daily) ---
    print(f"2. 获取 Wiki 日度流量...")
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

    # --- C. Steam Data / YouTube Fallback ---
    print(f"3. 获取 Steam 数据 (或 YouTube 替代)...")
    df_steam = pd.DataFrame()
    try:
        # 尝试获取 Steam 数据
        url = f"https://steamcharts.com/app/{config['STEAM_APP_ID']}"
        resp = requests.get(url, headers=REQUEST_HEADERS)
        soup = BeautifulSoup(resp.text, 'html.parser')
        table = soup.find('table', {'class': 'common-table'})
        
        if table:
            df_s = pd.read_html(StringIO(str(table)))[0]
            df_s = df_s[df_s['Month'] != 'Last 30 Days']
            df_s['date'] = pd.to_datetime(df_s['Month'], format='%B %Y') 
            df_s = df_s.set_index('date').sort_index()[['Avg. Players']].rename(columns={'Avg. Players': 'Steam_Players'})
            # 扩展为日度 (阶梯状)
            df_steam = df_s.resample('D').ffill()
        else:
            print("SteamCharts 未找到数据 (可能是未发售游戏)。尝试获取 YouTube 热度...")
            # 如果 Steam 没数据，改抓 YouTube 搜索热度
            pytrends.build_payload([config['GAME_NAME']], cat=0, timeframe=timeframe, gprop='youtube')
            df_yt = pytrends.interest_over_time().drop(columns=['isPartial'], errors='ignore')
            df_steam = df_yt.rename(columns={config['GAME_NAME']: 'YouTube_Engagement'})

    except Exception as e:
        print(f"Steam/YouTube Error: {e}")

    # --- 聚合 ---
    idx = pd.date_range(start, end)
    df = pd.DataFrame(index=idx)
    dfs_to_merge = [df for df in [df_trends, df_wiki, df_steam] if not df.empty]
    
    if dfs_to_merge:
        df = pd.concat([df] + dfs_to_merge, axis=1).fillna(0)
    
    # 简单平滑处理
    df_smooth = df.rolling(window=3, min_periods=1).mean()
    
    return df_smooth

# ================= 3. 可视化模块 (补全了图表 C) =================

def human_format(num, pos):
    if abs(num) >= 1e6: return f'{num*1e-6:.1f}M'
    if abs(num) >= 1e3: return f'{num*1e-3:.0f}K'
    return f'{int(num)}'

def visualize_daily_full(df, config):
    sns.set_style("whitegrid")
    save_dir = Path(os.getcwd())
    release_date = pd.to_datetime(config['RELEASE_DATE'])
    
    # --- 图 1: Google Search ---
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    if config['GAME_NAME'] in df.columns:
        ax1.plot(df.index, df[config['GAME_NAME']], label=f"Game: {config['GAME_NAME']}", color='#1f77b4', linewidth=2)
    if config['CULTURE_KEYWORD'] in df.columns:
        ax1.plot(df.index, df[config['CULTURE_KEYWORD']], label=f"Culture: {config['CULTURE_KEYWORD']}", color='#ff7f0e', linestyle='--', linewidth=2)
    
    ax1.axvline(release_date, color='red', linestyle='-', alpha=0.8, label='Event Date')
    ax1.set_title(f"Chart A: Brand vs. Culture Trend (Daily)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Search Index (0-100)", fontsize=12)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=10))
    plt.xticks(rotation=45)
    ax1.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(save_dir / "WhereWindsMeet_Chart_A.png", dpi=300)

    # --- 图 2: Wiki Views ---
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    if 'Wiki_Views' in df.columns:
        ax2.bar(df.index, df['Wiki_Views'], width=0.8, color='#2ca02c', alpha=0.6, label=f"Wiki: {config['WIKI_ARTICLE']}")
        ax2.plot(df.index, df['Wiki_Views'].rolling(7).mean(), color='darkgreen', linewidth=1.5, label="7-Day Avg")
    
    ax2.axvline(release_date, color='red', linestyle='-', alpha=0.8, label='Event Date')
    ax2.set_title(f"Chart B: Deep Learning Activity (Wiki Daily)", fontsize=14, fontweight='bold')
    ax2.yaxis.set_major_formatter(FuncFormatter(human_format))
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=10))
    plt.xticks(rotation=45)
    ax2.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(save_dir / "WhereWindsMeet_Chart_B.png", dpi=300)

    # --- 【补全】图 3: Engagement (Steam 或 YouTube) ---
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    
    has_steam = 'Steam_Players' in df.columns and df['Steam_Players'].max() > 0
    has_yt = 'YouTube_Engagement' in df.columns
    
    if has_steam:
        # 画 Steam 在线人数
        ax3.plot(df.index, df['Steam_Players'], color='#d62728', linewidth=2, label="Steam Avg Players")
        ax3.set_ylabel("Avg Players", fontsize=12)
        ax3.yaxis.set_major_formatter(FuncFormatter(human_format))
        title_text = "Chart C: Core Player Activity (Steam)"
    elif has_yt:
        # 画 YouTube 热度
        ax3.plot(df.index, df['YouTube_Engagement'], color='#c4302b', marker='D', markersize=4, linestyle='-', label="YouTube Interest")
        ax3.set_ylabel("Search Index (0-100)", fontsize=12)
        title_text = "Chart C: Digital Engagement (YouTube Proxy)"
    else:
        title_text = "Chart C: No Engagement Data Available"
    
    ax3.axvline(release_date, color='red', linestyle='-', alpha=0.8, label='Event Date')
    ax3.set_title(title_text, fontsize=14, fontweight='bold')
    ax3.xaxis.set_major_locator(MaxNLocator(nbins=10))
    plt.xticks(rotation=45)
    ax3.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(save_dir / "WhereWindsMeet_Chart_C.png", dpi=300)

    print(">>> 所有图表（A, B, C）生成完毕，正在显示...")
    plt.show()

if __name__ == "__main__":
    data = get_data(CONFIG)
    data.to_csv(CONFIG['CSV_FILENAME'])
    print(data.tail())
    visualize_daily_full(data, CONFIG)
