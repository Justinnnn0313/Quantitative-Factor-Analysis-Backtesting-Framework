import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import spearmanr
from scipy.stats import ttest_1samp
import matplotlib.pyplot as plt
'''
daily_data = pd.read_parquet('D:/桌面/stock data/daily_data.parquet')
industry = pd.read_parquet('D:/桌面/stock data/industry.parquet')
st_stocks = pd.read_parquet('D:/桌面/stock data/st.parquet')
suspended = pd.read_parquet('D:/桌面/stock data/停牌.parquet')

#print("daily_data columns:", daily_data.columns)
#print(daily_data.columns())

#print("industry columns:", industry.columns)
#print(industry.head())

#print("st_stocks columns:", st_stocks.columns)
#print(st_stocks.head())

#print("suspended columns:", suspended.columns)
#print(suspended.head())

daily_data = daily_data.reset_index()  # DATE 和 CODE变成列
daily_data = daily_data.rename(columns={
    'DY-ADJ_AF-OPEN_PRICE_2': 'open',
    'DY-ADJ_AF-CLOSE_PRICE_2': 'close',
    'DY-ADJ_AF-HIGHEST_PRICE_2': 'high',
    'DY-ADJ_AF-LOWEST_PRICE_2': 'low',
    'DY-BASIC-MARKET_VALUE': 'market_value'
})
daily_data = daily_data[['CODE','DATE','open','close','high','low','market_value']]

industry = industry.reset_index()  # CODE 和 DATE变成列
industry = industry[['DATE','CODE','LEVEL3_NAME']]  # 只保留必要列
industry.rename(columns={'LEVEL3_NAME':'industry'}, inplace=True)

st_long = st_stocks.reset_index().melt(id_vars='index', var_name='CODE', value_name='st_flag')
st_long.rename(columns={'index':'DATE'}, inplace=True)
st_long['st_flag'] = st_long['st_flag'].notnull().astype(int)

st_long = st_stocks.reset_index().melt(id_vars='index', var_name='CODE', value_name='st_flag')
st_long.rename(columns={'index':'DATE'}, inplace=True)
st_long['st_flag'] = st_long['st_flag'].notnull().astype(int)

suspended.rename(columns={'股票代码':'CODE','日期':'DATE','是否停牌':'suspend_flag'}, inplace=True)
suspended['suspend_flag'] = suspended['suspend_flag'].astype(int)
suspended['DATE'] = pd.to_datetime(suspended['DATE'])

for df in [daily_data, industry, st_long, suspended]:
    df['DATE'] = pd.to_datetime(df['DATE'].astype(str), errors='coerce')
    df['CODE'] = df['CODE'].astype(str)

#print(daily_data.head)
#print(industry.head)
#print(st_long.head)
#print(suspended.head)

#merged_sample = pd.merge(daily_data.head(1000), industry, on=['DATE', 'CODE'], how='left')
#print(merged_sample.head())


merged = pd.merge(daily_data, industry, on=['DATE','CODE'], how='left')
merged = pd.merge(merged, st_long, on=['DATE','CODE'], how='left')
merged = pd.merge(merged, suspended, on=['DATE','CODE'], how='left')

#print(merged.head())
#计算因子
merged = merged.sort_values(['CODE','DATE'])
merged['factor'] = merged.groupby('CODE')['close'].pct_change(5)

#print(merged.head(20))
#print(merged.columns)
#清理数据
#merge是保留原数据的，merged_c是清理后的数据
# 计算当日涨跌幅
merged['pct_change'] = merged.groupby('CODE')['close'].pct_change()
# 标记涨跌停股票（A股普通股票±10%，用9.9%避免浮点误差）
merged['is_limit'] = (merged['pct_change'].abs() >= 0.099).astype(int)
#剔除ST股票、停牌股票、涨跌停股票  
merged_c = merged[
    (merged['st_flag'] == 0) &
    (merged['suspend_flag'] == 0)&
    (merged['is_limit'] == 0) 
]
#这里我未能成功剔除上市不满60天的股票，因为没有上市日期这一列数据

#计算收益率 
merged_c['return'] = merged_c.groupby('CODE')['open'].shift(-1) / merged_c['open'] - 1
#print(merged.head(20))


#因子值标准化
#方法一：Z-score标准化
merged_c['factor_zscore'] = merged_c.groupby('DATE')['factor'].transform(
    lambda x: (x - x.mean()) / x.std()
)
#方法二：Rank based标准化
merged_c['factor_rank'] = merged_c.groupby('DATE')['factor'].transform(
    lambda x: x.rank(method='average') / len(x)
)
#print(merged_c.head(20)) 
#因子中性化
factor_list = ['factor_zscore', 'factor_rank']
def double_neutralize(df, factor_col):
    """
    同时对市值和行业进行中性化
    """
    # 计算 log 市值
    df['log_mv'] = np.log(df['market_value'].replace(0, np.nan))
    
    # 去除空值
    df = df.dropna(subset=['log_mv', 'industry', factor_col])
    
    def single_date_reg(group):
        if len(group) < 10:
            group[f'{factor_col}_double_neutral'] = group[factor_col]
            return group
        
        try:
            # 生成行业哑变量
            ind_dummies = pd.get_dummies(
                group['industry'], 
                drop_first=True,
                prefix='ind',
                dtype=float
            )
            
            # 构造 X：市值 + 行业哑变量
            X = pd.concat([group[['log_mv']], ind_dummies], axis=1)
            
            y = group[factor_col].values
            X_array = X.values
            X_array = sm.add_constant(X_array)
            
            model = sm.OLS(y, X_array).fit()
            group[f'{factor_col}_double_neutral'] = model.resid
            
        except Exception as e:
            group[f'{factor_col}_double_neutral'] = group[factor_col]
        
        return group
    df = df.groupby('DATE', group_keys=False).apply(single_date_reg)
    df = df.drop(columns=['log_mv'])
    return df

# 执行双重中性化
merged_c = double_neutralize(merged_c, 'factor_zscore')
merged_c = double_neutralize(merged_c, 'factor_rank')

# 保留中性化后的因子列
neutral_cols = [
    'CODE', 'DATE', 
    'factor_zscore_double_neutral','factor_rank_double_neutral'
]
'''
'''
save_path = 'D:/桌面/stock data/merged_neutralized.parquet'
merged_c.to_parquet(save_path, compression='snappy')
print(f"中性化数据已保存至: {save_path}")
'''

# ==================== 读取中性化数据 ====================
# 下次运行时直接读取
merged_c = pd.read_parquet('D:/桌面/stock data/merged_neutralized.parquet')
print(f"数据读取完成，共 {len(merged_c)} 行")

#计算总体IC
factor_list = ['factor_zscore_double_neutral', 'factor_rank_double_neutral']

for factor in factor_list:
    df_valid = merged_c.dropna(subset=[factor, 'return'])
    ic_value, p_value = spearmanr(df_valid[factor], df_valid['return'])
    
    print(f"Factor: {factor}")
    print(f"总体IC: {ic_value:.4f}, p-value: {p_value:.6f}")
    print("-" * 40)


factor_list = ['factor_zscore_double_neutral', 'factor_rank_double_neutral']

# 存储每个因子每日IC
ic_dict = {factor: [] for factor in factor_list}

dates = merged_c['DATE'].drop_duplicates().sort_values()

def ic_plot_merged(merged_c: pd.DataFrame, factor: str):
    """
    绘制 IC 时间序列和累积 IC 图
    - merged_c: 包含因子和收益的 DataFrame
        必须包含列: 'CODE', 'DATE', factor, 'return'
    - factor: 因子列名 (例如 'factor_zscore_double_neutral')
    """

    # 确保 DATE 是 datetime
    merged_c['DATE'] = pd.to_datetime(merged_c['DATE'])

    # 按日期排序
    merged_c = merged_c.sort_values(['CODE', 'DATE'])

    # 计算下一期收益对应的列（下一日开盘收益）
    merged_c['forward_return'] = merged_c.groupby('CODE')['return'].shift(-1)

    # 去掉缺失值
    df_valid = merged_c.dropna(subset=[factor, 'forward_return'])

    # 按日期计算每日 IC
    daily_ic = df_valid.groupby('DATE').apply(lambda x: x[factor].corr(x['forward_return']))

    # 累积 IC
    cumulative_ic = daily_ic.cumsum()

    # IC 的均值和标准差
    ic_mean = daily_ic.mean()
    ic_std = daily_ic.std()

    # 绘图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # 1. 每日 IC 时间序列
    ax1.plot(daily_ic.index, daily_ic.values, linewidth=1, label='Daily IC')
    ax1.axhline(ic_mean, color='r', linestyle='--', linewidth=1, label=f'Mean IC: {ic_mean:.4f}')
    ax1.fill_between(daily_ic.index, ic_mean - ic_std, ic_mean + ic_std, color='r', alpha=0.2, label=f'±1 Std: {ic_std:.4f}')
    ax1.set_title(f'IC Time Series - {factor}', fontsize=14)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('IC')
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.6)

    # 2. 累积 IC
    ax2.plot(cumulative_ic.index, cumulative_ic.values, linewidth=1, color='b')
    ax2.set_title(f'Cumulative IC - {factor}', fontsize=14)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Cumulative IC')
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()

factor_list = ['factor_zscore_double_neutral', 'factor_rank_double_neutral']

for f in factor_list:
    ic_plot_merged(merged_c, f)
'''
for i in range(1, len(dates)):
    current_date = dates.iloc[i]
    prev_date = dates.iloc[i-1]  # 上一期因子日期
    
    # 上一期因子
    df_prev = merged_c[merged_c['DATE'] == prev_date]
    
    # 本期收益
    df_current = merged_c[merged_c['DATE'] == current_date]
    
    for factor in factor_list:
        # 合并上期因子和本期收益，只保留两者都有的股票
        merged_temp = pd.merge(
            df_prev[['CODE', factor]],
            df_current[['CODE', 'return']],
            on='CODE',
            how='inner'
        )
        
        if len(merged_temp) > 2:  # 至少3只股票
            ic = merged_temp[factor].corr(merged_temp['return'])  # Pearson相关
        else:
            ic = np.nan
        
        ic_dict[factor].append({'DATE': current_date, 'IC': ic})
'''
'''
# 转成 DataFrame
ic_df = {factor: pd.DataFrame(ic_dict[factor]) for factor in factor_list}

# 计算IC序列统计量和t检验
for factor in factor_list:
    df_ic = ic_df[factor].dropna()
    ic_mean = df_ic['IC'].mean()
    ic_std = df_ic['IC'].std()
    t_stat, p_value = ttest_1samp(df_ic['IC'], 0)
    
    print(f"Factor: {factor}")
    print(f"IC均值: {ic_mean:.4f}")
    print(f"IC标准差: {ic_std:.4f}")
    print(f"t-stat: {t_stat:.4f}, p-value: {p_value:.6f}")
    print("-"*50)

plt.figure(figsize=(12,6))

for factor in factor_list:
    df_ic = ic_df[factor].dropna()
    df_ic['DATE'] = pd.to_datetime(df_ic['DATE'])
    df_ic = df_ic.sort_values('DATE')
    print(df_ic.head(30))
    # 计算累计IC
    df_ic['Cumulative_IC'] = df_ic['IC'].cumsum()
    
    # 绘制曲线
    plt.plot(df_ic['DATE'], df_ic['Cumulative_IC'], label=factor)

plt.title('Cumulative IC over Time')
plt.xlabel('Date')
plt.ylabel('Cumulative IC')
plt.axhline(0, color='gray', linestyle='--', linewidth=1)
plt.legend()
plt.grid(True)
plt.show()
'''
'''
#计算IC值

factor_list = ['factor_zscore_double_neutral', 'factor_rank_double_neutral']

# 存储每一天的IC
ic_dict = {factor: [] for factor in factor_list}
dates = merged_c['DATE'].drop_duplicates().sort_values()
for date in dates:
    df_date = merged_c[merged_c['DATE'] == date]
    for factor in factor_list:
        # 计算Spearman等级相关系数
        valid = df_date.dropna(subset=[factor, 'return'])
        if len(valid) > 2:
            ic, _ = spearmanr(valid[factor], valid['return'])
        else:
            ic = np.nan
        ic_dict[factor].append({'DATE': date, 'IC': ic})

# 转为DataFrame
ic_df = {factor: pd.DataFrame(ic_dict[factor]) for factor in factor_list}

#IC序列统计与检验
for factor in factor_list:
    df_ic = ic_df[factor].dropna()
    ic_mean = df_ic['IC'].mean()
    ic_std = df_ic['IC'].std()
    t_stat, p_value = ttest_1samp(df_ic['IC'], 0)
    print(f"Factor: {factor}")
    print(f"IC均值: {ic_mean:.6f}, IC标准差: {ic_std:.6f}, t-stat: {t_stat:.6f}, p-value: {p_value:.6f}\n")


#分层回测
n = 5  
backtest_results = {}

for factor in factor_list:
    df_bt = merged_c.copy()
    df_bt = df_bt.dropna(subset=[factor, 'return'])
    
    df_bt['rank_group'] = df_bt.groupby('DATE')[factor].transform(
        lambda x: pd.qcut(x, n, labels=False, duplicates='drop')
    )
    
    # 计算每层每日收益
    layer_returns = df_bt.groupby(['DATE', 'rank_group'])['return'].mean().unstack()
    
    # 检查并clip层级收益
    #print(f"Before clip - Max: {layer_returns.max().max():.4f}, Min: {layer_returns.min().min():.4f}")
    
    # 限制单日层级收益
    #layer_returns = layer_returns.clip(-0.3, 0.5)  # -30% 到 50%
    
    print(f"After clip - Max: {layer_returns.max().max():.4f}, Min: {layer_returns.min().min():.4f}")
    
    # 累计收益
    cum_returns = (1 + layer_returns).cumprod()
    backtest_results[factor] = {
        'layer_returns': layer_returns,
        'cum_returns': cum_returns
    }


for factor in factor_list:
    # 处理IC累积
    ic_entries = [v for v in ic_dict[factor] if v['IC'] is not None and not pd.isna(v['IC'])]
    if not ic_entries:
        print(f"No valid IC data for {factor}, skipping...")
        continue

    ic_values = [v['IC'] for v in ic_entries]
    ic_dates = [v['DATE'] for v in ic_entries]
    cum_ic = pd.Series(ic_values, index=pd.to_datetime(ic_dates)).cumsum()

    # 分层回测
    cum_returns = backtest_results[factor]['cum_returns'].copy()
    cum_returns.index = pd.to_datetime(cum_returns.index, errors='coerce')

    plt.figure(figsize=(16,6))

    # IC累积图
    plt.subplot(1,2,1)
    plt.plot(cum_ic.index, cum_ic, marker='o', markersize=3)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.title(f'Cumulative IC - {factor}')
    plt.xlabel('Date')
    plt.ylabel('Cumulative IC')
    plt.xticks(rotation=45)
    plt.grid(True)

    # 分层回测图 - 使用对数坐标
    plt.subplot(1,2,2)
    for col in cum_returns.columns:
        # 过滤掉太小的值（接近0会导致log出错）
        data = cum_returns[col].copy()
        data[data < 1e-10] = 1e-10  # 设置最小值
        plt.plot(cum_returns.index, data, label=f'Layer {col}')
    
    plt.yscale('log')  # 使用对数坐标！
    plt.title(f'Factor Layer Backtest (Log Scale) - {factor}')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (Log Scale)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.show()
    '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def factor_backtest_simple(merged_c, factor_list, n_group=5, path=None, title_prefix=''):
    """
    简单分层回测函数
    merged_c: 包含因子和收益的 DataFrame
        必须包含: ['CODE','DATE',factor_list,'return']
    factor_list: 因子列名列表
    n_group: 分层数量
    path: 保存图表/数据的路径 (可选)
    title_prefix: 图表标题前缀 (可选)
    """
    final_results = []

    for factor in factor_list:
        # 去掉缺失值
        df_bt = merged_c.dropna(subset=[factor, 'return']).copy()

        # 按日期分组排名并分层
        df_bt['rank_group'] = df_bt.groupby('DATE')[factor].transform(
            lambda x: pd.qcut(x.rank(method='first'), n_group, labels=False)
        )

        # 每层每日收益率均值
        layer_returns = df_bt.groupby(['DATE','rank_group'])['return'].mean().unstack()

        # 累积净值
        cum_returns = (1 + layer_returns).cumprod()

        # 绘图
        plt.figure(figsize=(16,8))
        for col in cum_returns.columns:
            plt.plot(cum_returns.index, cum_returns[col], label=f'Layer {col}')
        plt.title(f'{title_prefix} Factor Backtest - {factor}')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()

        if path:
            plt.savefig(f"{path}/{factor}_backtest.png")
            cum_returns.to_excel(f"{path}/{factor}_cum_returns.xlsx")
        plt.show()
        plt.close()

        # 统计信息
        last_day_ret = (cum_returns.iloc[-1] / cum_returns.iloc[-2] - 1) * 100
        total_ret = (cum_returns.iloc[-1] / cum_returns.iloc[0] - 1) * 100

        final_results.append({
            'factor': factor,
            'last_day_ret': last_day_ret.mean(),
            'total_ret': total_ret.mean()
        })

    return pd.DataFrame(final_results)

factor_list = ['factor_zscore_double_neutral', 'factor_rank_double_neutral']
result = factor_backtest_simple(merged_c, factor_list, n_group=5, path='D:/桌面/stock data', title_prefix='Backtest')
print(result)
