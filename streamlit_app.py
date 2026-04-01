import streamlit as st
import sqlite3
import pandas as pd
import pyupbit
import plotly.express as px
import plotly.graph_objects as go

COINS = {"KRW-BTC": "비트코인(BTC)", "KRW-ETH": "이더리움(ETH)", "KRW-XRP": "리플(XRP)", "KRW-SOL": "솔라나(SOL)"}

def get_connection():
    return sqlite3.connect('bitcoin_trades.db')

def load_data(ticker=None):
    conn = get_connection()
    if ticker:
        df = pd.read_sql_query("SELECT * FROM trades WHERE ticker = ? ORDER BY timestamp ASC", conn, params=(ticker,))
    else:
        df = pd.read_sql_query("SELECT * FROM trades ORDER BY timestamp ASC", conn)
    conn.close()
    return df

def main():
    st.title('AI Auto-Trading Dashboard (Claude)')

    # 코인 선택 필터
    selected = st.selectbox("코인 선택", ["전체"] + list(COINS.values()), index=0)

    ticker = None
    if selected != "전체":
        ticker = [k for k, v in COINS.items() if v == selected][0]

    df = load_data(ticker)
    if df.empty:
        st.warning('거래 데이터가 없습니다.')
        return

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 기본 통계
    st.header('기본 통계')
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("총 거래 횟수", len(df))
    with col2:
        st.metric("첫 거래", df['timestamp'].min().strftime('%Y-%m-%d'))
    with col3:
        st.metric("마지막 거래", df['timestamp'].max().strftime('%Y-%m-%d'))

    # 거래 결정 분포
    st.header('매매 결정 분포')
    decision_counts = df['decision'].value_counts()
    if not decision_counts.empty:
        fig = px.pie(values=decision_counts.values, names=decision_counts.index, title='Buy / Sell / Hold')
        st.plotly_chart(fig)

    # 코인별 가격 차트 + 매매 포인트
    price_col = 'coin_krw_price' if 'coin_krw_price' in df.columns else 'btc_krw_price'
    balance_col = 'coin_balance' if 'coin_balance' in df.columns else 'btc_balance'

    if ticker:
        st.header(f'{selected} 가격 + 매매 포인트')
        market_df = pyupbit.get_ohlcv(ticker, interval="day", count=90)
        if market_df is not None and not market_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=market_df.index, y=market_df['close'], mode='lines', name='Price', line=dict(color='gray', width=2)))
            buy_pts = df[df['decision'] == 'buy']
            sell_pts = df[df['decision'] == 'sell']
            if not buy_pts.empty:
                fig.add_trace(go.Scatter(x=buy_pts['timestamp'], y=buy_pts[price_col], mode='markers', name='Buy', marker=dict(color='green', size=10, symbol='triangle-up')))
            if not sell_pts.empty:
                fig.add_trace(go.Scatter(x=sell_pts['timestamp'], y=sell_pts[price_col], mode='markers', name='Sell', marker=dict(color='red', size=10, symbol='triangle-down')))
            fig.update_layout(xaxis_title='Date', yaxis_title='Price (KRW)', hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)

    # 잔고 변화
    st.header('KRW 잔고 변화')
    fig = px.line(df, x='timestamp', y='krw_balance', title='KRW Balance')
    st.plotly_chart(fig)

    if balance_col in df.columns:
        st.header(f'{selected if ticker else "코인"} 잔고 변화')
        fig = px.line(df, x='timestamp', y=balance_col, title='Coin Balance')
        st.plotly_chart(fig)

    # 가격 변화
    if price_col in df.columns:
        st.header('코인 가격 변화')
        fig = px.line(df, x='timestamp', y=price_col, title='Coin Price (KRW)')
        st.plotly_chart(fig)

    # 거래 내역
    st.header('거래 내역')
    st.dataframe(df)

if __name__ == "__main__":
    main()
