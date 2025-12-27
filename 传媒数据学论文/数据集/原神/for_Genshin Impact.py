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

# ================= 1. 游戏配置区 (聚焦：第一次海灯节/1.3版本) =================
CONFIG = {
    "GAME_NAME": "Genshin Impact",
    
    # 【核心策略】
    # 第一次海灯节的核心是让全球玩家通过游戏体验了“元宵节”放飞孔明灯的习俗。
    # 关键词设定为 "Lantern Festival" (元宵节)，观察游戏是否带动了这一传统节日的讨论。
    "CULTURE_KEYWORD": "Lantern Festival",  
    
    # 【维基百科】
    # 验证玩家是否去查阅了现实中 "Lantern Festival" 的起源和习俗。
    "WIKI_ARTICLE": "Lantern_Festival", 
    
    # Steam ID 为空 (当时未登录Steam)
    "STEAM_APP_ID": None,            
    
    # 【关键时间点】
    # 1.3版本“明霄升海平”更新日期。
    # 注：2021年的现实春节是2月12日，元宵节是2月26日。
    # 游戏发布(2月3日)处于节日预热期，时间点非常紧凑。
    "RELEASE_DATE": "2021-02-03",
    
    "CSV_FILENAME": "genshin_1st_lantern_rite_data.csv"
}
# 通用请求头
REQUEST_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# ================= 2. 数据获取模块 =================

def get_data(config):
    print(f">>> 开始分析: {config['GAME_NAME']}")
    
    release = pd.to_datetime(config['RELEASE_DATE'])
    # 原神是长线运营，建议观察发布后更长的时间，或者锁定到每年的春节(1-2月)
    # 这里保持前后6个月的标准
    start = release - pd.DateOffset(months=6)
    end = release + pd.DateOffset(months=6)
    if end > pd.Timestamp.now(): end = pd.Timestamp.now()
    timeframe = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"
    
    pytrends = TrendReq(hl='en-US', tz=360, timeout=30) 
    
    # --- A. Google Trends (Web Search: 游戏知名度 vs 文化知名度) ---
    print("1. 获取 Google Web Search (游戏 vs 文化)...")
    try:
        keywords = [config['GAME_NAME'], config['CULTURE_KEYWORD']]
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe, gprop='')
        df_trends = pytrends.interest_over_time().drop(columns=['isPartial'], errors='ignore')
    except Exception as e:
        print(f"Web Trends Error: {e}")
        df_trends = pd.DataFrame()

    time.sleep(2) # 防封

    # --- B. Wikipedia Views (深度学习) ---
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

    # --- C. YouTube Search Interest (替代 Steam 作为活跃度指标) ---
    # 原神 Steam 数据无效，改用 YouTube 搜索热度代表玩家活跃度(攻略/二创)
    print("3. 获取 YouTube Search (替代 Steam)...")
    try:
        pytrends.build_payload([config['GAME_NAME']], cat=0, timeframe=timeframe, gprop='youtube')
        df_yt = pytrends.interest_over_time().drop(columns=['isPartial'], errors='ignore')
        # 重命名以方便识别
        df_yt = df_yt.rename(columns={config['GAME_NAME']: 'YouTube_Engagement'})
    except Exception as e:
        print(f"YouTube Trends Error: {e}")
        df_yt = pd.DataFrame()

    # --- D. Steam Data (逻辑判断：如果 ID 为 None 则跳过) ---
    df_steam = pd.DataFrame()
    if config['STEAM_APP_ID']:
        print(f"4. 获取 Steam 在线人数...")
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
    else:
        print("4. 检测到 Steam ID 为空，跳过 Steam 数据抓取。")

    # --- 聚合 ---
    idx = pd.date_range(start, end)
    df = pd.DataFrame(index=idx)
    # 合并所有非空数据框
    dfs_to_merge = [df for df in [df_trends, df_wiki, df_yt, df_steam] if not df.empty]
    
    if dfs_to_merge:
        df = pd.concat([df] + dfs_to_merge, axis=1).fillna(0)
    
    # Resample (2 Month End)
    df_resampled = df.resample('2ME').mean()
    df_resampled.index = df_resampled.index - pd.DateOffset(months=1)
    
    return df_resampled

# ================= 3. 分离式可视化 (针对原神适配图表 C) =================

def human_format(num, pos):
    """ 将数字转换为 K (千) 或 M (百万) """
    if abs(num) >= 1e6: return f'{num*1e-6:.1f}M'
    if abs(num) >= 1e3: return f'{num*1e-3:.0f}K'
    return f'{int(num)}'

def visualize_separated(df, config):
    sns.set_style("whitegrid")
    save_dir = Path(os.getcwd())
    release_date = pd.to_datetime(config['RELEASE_DATE'])
    
    # ================= 图 1: Google Web Trends =================
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    game_col = config['GAME_NAME']
    culture_col = config['CULTURE_KEYWORD']
    
    if game_col in df.columns:
        ax1.plot(df.index, df[game_col], label=f"Game Brand: {game_col}", color='#1f77b4', linewidth=3)
    if culture_col in df.columns:
        ax1.plot(df.index, df[culture_col], label=f"Cultural Term: {culture_col}", color='#ff7f0e', linestyle='--', linewidth=2.5)
    
    ax1.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')
    ax1.set_title(f"Chart A: Brand vs. Culture Awareness (Web Search)", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Search Index (0-100)", fontsize=12)
    ax1.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(save_dir / "Chart_A_Web_Search.png", dpi=300)

    # ================= 图 2: Wikipedia Views =================
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    wiki_col = 'Wiki_Views'
    if wiki_col in df.columns:
        ax2.bar(df.index, df[wiki_col], width=20, color='#2ca02c', alpha=0.7, label=f"Wiki: {config['WIKI_ARTICLE']}")
    
    ax2.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')
    ax2.set_title(f"Chart B: Deep Cultural Interest (Wiki Views)", fontsize=14, fontweight='bold')
    ax2.yaxis.set_major_formatter(FuncFormatter(human_format))
    ax2.set_ylabel("Monthly Views (Real Count)", fontsize=12)
    ax2.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(save_dir / "Chart_A_Wiki_Views.png", dpi=300)

    # ================= 图 3: Engagement (YouTube 替代 Steam) =================
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    
    # 逻辑：如果没有 Steam 数据，就画 YouTube 数据
    if 'Steam_Players' in df.columns and df['Steam_Players'].sum() > 0:
        # 有 Steam 数据的情况 (如黑神话)
        ax3.plot(df.index, df['Steam_Players'], color='#d62728', marker='o', linewidth=2, label="Steam Players")
        ax3.set_ylabel("Avg. Players", fontsize=12)
        ax3.yaxis.set_major_formatter(FuncFormatter(human_format))
        title_text = "Core Engagement (Steam Players)"
    elif 'YouTube_Engagement' in df.columns:
        # 没有 Steam 数据的情况 (如原神)
        ax3.plot(df.index, df['YouTube_Engagement'], color='#c4302b', marker='D', linewidth=2, label="YouTube Search Interest")
        ax3.set_ylabel("Search Index (0-100)", fontsize=12)
        title_text = "Digital Engagement (YouTube Interest Proxy)"
    else:
        title_text = "No Engagement Data Available"

    ax3.axvline(release_date, color='red', linestyle=':', alpha=0.8, label='Launch Date')
    ax3.set_title(f"Chart C: {title_text}", fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig(save_dir / "Chart_C_Engagement.png", dpi=300)

    print(">>> 正在显示所有图表...")
    plt.show()

# ================= 运行 =================
if __name__ == "__main__":
    data = get_data(CONFIG)
    data.to_csv(CONFIG['CSV_FILENAME'])
    print(f"\n数据已保存至: {CONFIG['CSV_FILENAME']}")
    print(data)
    visualize_separated(data, CONFIG)
