import os
from dotenv import load_dotenv
import pyupbit
import pandas as pd
import json
import ta
from ta.utils import dropna
import time
import requests
import base64
from PIL import Image
import io
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, ElementClickInterceptedException, WebDriverException, NoSuchElementException
import logging
from youtube_transcript_api import YouTubeTranscriptApi
import anthropic
import sqlite3
from datetime import datetime, timedelta
import schedule

# .env 파일에 저장된 환경 변수를 불러오기
load_dotenv(override=True)

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 매매할 코인 목록
COINS = ["KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL"]

# 코인별 뉴스 검색 키워드
COIN_NEWS_KEYWORDS = {
    "KRW-BTC": "bitcoin OR btc",
    "KRW-ETH": "ethereum OR eth",
    "KRW-XRP": "xrp OR ripple",
    "KRW-SOL": "solana OR sol crypto",
}

# 코인별 한글 이름
COIN_NAMES = {
    "KRW-BTC": "비트코인(BTC)",
    "KRW-ETH": "이더리움(ETH)",
    "KRW-XRP": "리플(XRP)",
    "KRW-SOL": "솔라나(SOL)",
}

# Upbit 객체 생성
access = os.getenv("UPBIT_ACCESS_KEY")
secret = os.getenv("UPBIT_SECRET_KEY")
if not access or not secret:
    logger.error("API keys not found. Please check your .env file.")
    raise ValueError("Missing API keys. Please check your .env file.")
upbit = pyupbit.Upbit(access, secret)

# Claude API 클라이언트
claude_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

### SQLite 데이터베이스 관련 함수
def init_db():
    conn = sqlite3.connect('bitcoin_trades.db')
    c = conn.cursor()
    # ticker 컬럼이 있는 새 테이블
    c.execute('''CREATE TABLE IF NOT EXISTS trades
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  ticker TEXT DEFAULT 'KRW-BTC',
                  decision TEXT,
                  percentage INTEGER,
                  reason TEXT,
                  coin_balance REAL,
                  krw_balance REAL,
                  coin_avg_buy_price REAL,
                  coin_krw_price REAL,
                  reflection TEXT)''')
    conn.commit()
    return conn

def log_trade(conn, ticker, decision, percentage, reason, coin_balance, krw_balance, coin_avg_buy_price, coin_krw_price, reflection=''):
    c = conn.cursor()
    timestamp = datetime.now().isoformat()
    c.execute("""INSERT INTO trades
                 (timestamp, ticker, decision, percentage, reason, coin_balance, krw_balance, coin_avg_buy_price, coin_krw_price, reflection)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
              (timestamp, ticker, decision, percentage, reason, coin_balance, krw_balance, coin_avg_buy_price, coin_krw_price, reflection))
    conn.commit()

def get_recent_trades(conn, ticker=None, days=7):
    c = conn.cursor()
    seven_days_ago = (datetime.now() - timedelta(days=days)).isoformat()
    if ticker:
        c.execute("SELECT * FROM trades WHERE timestamp > ? AND ticker = ? ORDER BY timestamp DESC", (seven_days_ago, ticker))
    else:
        c.execute("SELECT * FROM trades WHERE timestamp > ? ORDER BY timestamp DESC", (seven_days_ago,))
    columns = [column[0] for column in c.description]
    return pd.DataFrame.from_records(data=c.fetchall(), columns=columns)

def calculate_performance(trades_df):
    if trades_df.empty:
        return 0
    initial_balance = trades_df.iloc[-1]['krw_balance'] + trades_df.iloc[-1]['coin_balance'] * trades_df.iloc[-1]['coin_krw_price']
    final_balance = trades_df.iloc[0]['krw_balance'] + trades_df.iloc[0]['coin_balance'] * trades_df.iloc[0]['coin_krw_price']
    if initial_balance == 0:
        return 0
    return (final_balance - initial_balance) / initial_balance * 100

### AI 반성 및 개선 생성 함수 - Claude 사용
def generate_reflection(trades_df, current_market_data):
    performance = calculate_performance(trades_df)
    response = claude_client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system="You are an AI trading assistant tasked with analyzing recent trading performance and current market conditions to generate insights and improvements for future trading decisions.",
        messages=[
            {
                "role": "user",
                "content": f"""
                Recent trading data:
                {trades_df.to_json(orient='records')}

                Current market data:
                {json.dumps(current_market_data, default=str)}

                Overall performance in the last 7 days: {performance:.2f}%

                Please analyze this data and provide:
                1. A brief reflection on the recent trading decisions
                2. Insights on what worked well and what didn't
                3. Suggestions for improvement in future trading decisions
                4. Any patterns or trends you notice in the market data

                Limit your response to 250 words or less.
                """
            }
        ]
    )
    return response.content[0].text

### 보조지표 추가 함수
def add_indicators(df):
    indicator_bb = ta.volatility.BollingerBands(close=df['close'], window=20, window_dev=2)
    df['bb_bbm'] = indicator_bb.bollinger_mavg()
    df['bb_bbh'] = indicator_bb.bollinger_hband()
    df['bb_bbl'] = indicator_bb.bollinger_lband()
    df['rsi'] = ta.momentum.RSIIndicator(close=df['close'], window=14).rsi()
    macd = ta.trend.MACD(close=df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    df['sma_20'] = ta.trend.SMAIndicator(close=df['close'], window=20).sma_indicator()
    df['ema_12'] = ta.trend.EMAIndicator(close=df['close'], window=12).ema_indicator()
    # OBV (On-Balance Volume) - Joseph Granville (1963)
    df['obv'] = ta.volume.OnBalanceVolumeIndicator(close=df['close'], volume=df['volume']).on_balance_volume()
    return df

### 공포 탐욕 지수 조회
def get_fear_and_greed_index():
    url = "https://api.alternative.me/fng/"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        return data['data'][0]
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching Fear and Greed Index: {e}")
        return None

### 뉴스 데이터 가져오기 (코인별)
def get_coin_news(ticker):
    serpapi_key = os.getenv("SERPAPI_API_KEY")
    if not serpapi_key:
        logger.error("SERPAPI API key is missing.")
        return []
    url = "https://serpapi.com/search.json"
    keyword = COIN_NEWS_KEYWORDS.get(ticker, "crypto")
    params = {
        "engine": "google_news",
        "q": keyword,
        "api_key": serpapi_key
    }
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        news_results = data.get("news_results", [])
        headlines = []
        for item in news_results:
            headlines.append({"title": item.get("title", ""), "date": item.get("date", "")})
        return headlines[:5]
    except requests.RequestException as e:
        logger.error(f"Error fetching news for {ticker}: {e}")
        return []

### 유튜브 자막 데이터 가져오기
def get_combined_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id, languages=["ko", "en"])
        combined_text = ' '.join(entry.text for entry in transcript)
        return combined_text
    except Exception as e:
        logger.error(f"Error fetching YouTube transcript: {e}")
        return ""

### Selenium 관련 함수
def create_driver():
    env = os.getenv("ENVIRONMENT", "local")
    logger.info("ChromeDriver 설정 중...")
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    try:
        if env == "ec2":
            from webdriver_manager.chrome import ChromeDriverManager as CM
            service = Service(CM().install())
        else:  # local
            chrome_options.add_experimental_option('excludeSwitches', ['enable-logging'])
            from webdriver_manager.chrome import ChromeDriverManager
            service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        return driver
    except Exception as e:
        logger.error(f"ChromeDriver 생성 중 오류 발생: {e}")
        raise

def click_element_by_xpath(driver, xpath, element_name, wait_time=10):
    try:
        element = WebDriverWait(driver, wait_time).until(
            EC.presence_of_element_located((By.XPATH, xpath))
        )
        driver.execute_script("arguments[0].scrollIntoView(true);", element)
        element = WebDriverWait(driver, wait_time).until(
            EC.element_to_be_clickable((By.XPATH, xpath))
        )
        element.click()
        logger.info(f"{element_name} 클릭 완료")
        time.sleep(2)
    except TimeoutException:
        logger.error(f"{element_name} 요소를 찾는 데 시간이 초과되었습니다.")
    except ElementClickInterceptedException:
        logger.error(f"{element_name} 요소를 클릭할 수 없습니다.")
    except NoSuchElementException:
        logger.error(f"{element_name} 요소를 찾을 수 없습니다.")
    except Exception as e:
        logger.error(f"{element_name} 클릭 중 오류 발생: {e}")

def perform_chart_actions(driver):
    env = os.getenv("ENVIRONMENT", "local")
    if env == "local":
        time_menu = '//*[@id="fullChartiq"]/div/div/div[1]/div/div/cq-menu[1]/span'
        time_1h = '/html/body/div[1]/div/div[3]/span/div/div/div[1]/div/div/cq-menu[1]/cq-menu-dropdown/cq-item[8]'
        indicator_menu = '/html/body/div[1]/div/div[3]/span/div/div/div[1]/div/div/cq-menu[3]'
        bollinger = '/html/body/div[1]/div/div[3]/span/div/div/div[1]/div/div/cq-menu[3]/cq-menu-dropdown/cq-scroll/cq-studies/cq-studies-content/cq-item[14]'
    else:
        time_menu = "/html/body/div[1]/div[2]/div[3]/span/div/div/div[1]/div/div/cq-menu[1]"
        time_1h = "/html/body/div[1]/div[2]/div[3]/span/div/div/div[1]/div/div/cq-menu[1]/cq-menu-dropdown/cq-item[8]"
        indicator_menu = "/html/body/div[1]/div[2]/div[3]/span/div/div/div[1]/div/div/cq-menu[3]"
        bollinger = "/html/body/div[1]/div[2]/div[3]/span/div/div/div[1]/div/div/cq-menu[3]/cq-menu-dropdown/cq-scroll/cq-studies/cq-studies-content/cq-item[15]"

    click_element_by_xpath(driver, time_menu, "시간 메뉴")
    click_element_by_xpath(driver, time_1h, "1시간 옵션")
    click_element_by_xpath(driver, indicator_menu, "지표 메뉴")
    click_element_by_xpath(driver, bollinger, "볼린저 밴드 옵션")

def capture_chart_screenshot(ticker):
    """코인별 차트 스크린샷 캡처"""
    driver = None
    try:
        driver = create_driver()
        chart_url = f"https://upbit.com/full_chart?code=CRIX.UPBIT.{ticker}"
        driver.get(chart_url)
        logger.info(f"{ticker} 페이지 로드 완료")
        time.sleep(10)
        logger.info("차트 작업 시작")
        perform_chart_actions(driver)
        logger.info("차트 작업 완료")
        png = driver.get_screenshot_as_png()
        img = Image.open(io.BytesIO(png))
        img.thumbnail((2000, 2000))
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        base64_image = base64.b64encode(buffered.getvalue()).decode('utf-8')
        logger.info(f"{ticker} 스크린샷 캡처 완료.")
        return base64_image
    except Exception as e:
        logger.error(f"{ticker} 차트 캡처 중 오류 발생: {e}")
        return None
    finally:
        if driver:
            driver.quit()

### 메인 AI 트레이딩 로직 (코인별)
def ai_trading(ticker="KRW-BTC"):
    global upbit
    coin_currency = ticker.split("-")[1]  # BTC, ETH, XRP, SOL
    coin_name = COIN_NAMES.get(ticker, ticker)

    logger.info(f"===== {coin_name} 매매 판단 시작 =====")

    ### 데이터 가져오기
    # 1. 현재 투자 상태 조회
    all_balances = upbit.get_balances()
    filtered_balances = [b for b in all_balances if b['currency'] in [coin_currency, 'KRW']]

    # 2. 오더북(호가 데이터) 조회
    orderbook = pyupbit.get_orderbook(ticker)

    # 3. 차트 데이터 조회 및 보조지표 추가
    df_daily = pyupbit.get_ohlcv(ticker, interval="day", count=30)
    df_daily = dropna(df_daily)
    df_daily = add_indicators(df_daily)

    df_hourly = pyupbit.get_ohlcv(ticker, interval="minute60", count=24)
    df_hourly = dropna(df_hourly)
    df_hourly = add_indicators(df_hourly)

    # 4. 공포 탐욕 지수 가져오기
    fear_greed_index = get_fear_and_greed_index()

    # 5. 코인별 뉴스 헤드라인 가져오기
    news_headlines = get_coin_news(ticker)

    # 6. 워뇨띠 전략 가져오기
    try:
        with open("strategy.txt", "r", encoding="utf-8") as f:
            youtube_transcript = f.read()
    except FileNotFoundError:
        logger.warning("strategy.txt not found, fetching from YouTube...")
        youtube_transcript = get_combined_transcript("3XbtEX3jUv4")
        with open("strategy.txt", "w", encoding="utf-8") as f:
            f.write(youtube_transcript)

    # 7. Selenium으로 차트 캡처
    chart_image = capture_chart_screenshot(ticker)

    ### AI에게 데이터 제공하고 판단 받기 (Claude API + Tool Use)
    try:
        with sqlite3.connect('bitcoin_trades.db') as conn:
            recent_trades = get_recent_trades(conn, ticker=ticker)

            current_market_data = {
                "fear_greed_index": fear_greed_index,
                "news_headlines": news_headlines,
                "orderbook": orderbook,
                "daily_ohlcv": df_daily.tail(5).to_json(),
                "hourly_ohlcv": df_hourly.tail(5).to_json()
            }

            reflection = generate_reflection(recent_trades, current_market_data)

            trading_tool = {
                "name": "make_trading_decision",
                "description": f"Make a trading decision for {coin_name}.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "decision": {
                            "type": "string",
                            "enum": ["buy", "sell", "hold"],
                            "description": "The trading decision"
                        },
                        "percentage": {
                            "type": "integer",
                            "description": f"For buy: percentage (1-100) of available KRW. For sell: percentage (1-100) of held {coin_currency}. For hold: 0."
                        },
                        "reason": {
                            "type": "string",
                            "description": "The reason for the trading decision"
                        }
                    },
                    "required": ["decision", "percentage", "reason"]
                }
            }

            user_content = []
            if chart_image:
                user_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": chart_image
                    }
                })
            user_content.append({
                "type": "text",
                "text": f"""You are analyzing {coin_name} ({ticker}).

Current investment status: {json.dumps(filtered_balances)}
Orderbook: {json.dumps(orderbook)}
Daily OHLCV with indicators (30 days): {df_daily.to_json()}
Hourly OHLCV with indicators (24 hours): {df_hourly.to_json()}
Recent news headlines: {json.dumps(news_headlines)}
Fear and Greed Index: {json.dumps(fear_greed_index)}"""
            })

            response = claude_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4096,
                tools=[trading_tool],
                tool_choice={"type": "tool", "name": "make_trading_decision"},
                system=f"""You are an expert in cryptocurrency investing. You are currently analyzing {coin_name} ({ticker}). Analyze the provided data and determine whether to buy, sell, or hold at the current moment. Consider the following in your analysis:

- Technical indicators and market data for {coin_name}
- Recent news headlines and their potential impact on {coin_name} price
- The Fear and Greed Index and its implications
- Overall market sentiment
- Patterns and trends visible in the chart image
- Recent trading performance and reflection

Recent trading reflection:
{reflection}

Particularly important is to always refer to the trading method of 'Wonyyotti', a legendary Korean investor, to assess the current situation and make trading decisions. Wonyyotti's trading method is as follows:

{youtube_transcript}

Based on Wonyyotti's method, analyze the current market situation for {coin_name}.

Additionally, you MUST apply ALL 5 supplementary trading rules below. Each rule is based on a historically proven investment theory. Evaluate each rule independently, then synthesize all signals for your final decision.

=== SUPPLEMENTARY RULE 1: RSI Overbought/Oversold ===
[Theory: Relative Strength Index by J. Welles Wilder, 1978]
[Principle: RSI measures momentum. Extreme values indicate potential reversals.]

- Daily RSI < 30: OVERSOLD → Strong buy signal. Consider 30-50% of available KRW.
- Daily RSI 30-40: Approaching oversold → Moderate buy signal. Consider 15-25%.
- Daily RSI 40-60: Neutral → No signal from RSI alone.
- Daily RSI 60-70: Approaching overbought → Caution. Reduce position or hold.
- Daily RSI > 70: OVERBOUGHT → Strong sell signal. Consider selling 30-50% of held coins.

IMPORTANT: RSI signals are STRONGER when confirmed by Bollinger Band position:
- RSI < 30 + Price near lower Bollinger Band = Very strong buy
- RSI > 70 + Price near upper Bollinger Band = Very strong sell

=== SUPPLEMENTARY RULE 2: Fear & Greed + News Sentiment ===
[Theory: Contrarian Investing - Warren Buffett's "Be fearful when others are greedy, greedy when others are fearful"]
[Data: Fear & Greed Index by alternative.me + Google News headlines]

- Fear & Greed < 15 (Extreme Fear) + News mixed/positive → Contrarian buy (20-30%). Smart money accumulates here.
- Fear & Greed < 15 + News strongly negative → Wait. Fear may deepen. Do NOT catch a falling knife.
- Fear & Greed 15-40 (Fear) → Standard accumulation zone. Small buys (10-20%).
- Fear & Greed 40-60 (Neutral) → No signal. Follow other rules.
- Fear & Greed 60-75 (Greed) → Caution. Tighten stop-losses.
- Fear & Greed > 75 (Extreme Greed) → Take profits. Sell 20-30%.
- Fear & Greed > 85 → Strong sell signal. Sell 40-50%. Historically, crashes follow extreme greed.

=== SUPPLEMENTARY RULE 3: MACD Crossover ===
[Theory: Moving Average Convergence Divergence by Gerald Appel, 1979]
[Principle: MACD crossing its signal line indicates trend changes.]

- MACD crosses ABOVE signal line (Golden Cross) → Buy signal.
  - If MACD was deeply negative before crossing → Stronger signal (trend reversal from bearish to bullish).
  - Consider buying 20-30% of available KRW.
- MACD crosses BELOW signal line (Dead Cross) → Sell signal.
  - If MACD was positive before crossing → Stronger signal (trend reversal from bullish to bearish).
  - Consider selling 20-30% of held coins.
- MACD histogram (macd_diff) increasing → Momentum strengthening in current direction.
- MACD histogram decreasing → Momentum weakening. Prepare for potential reversal.

IMPORTANT: MACD signals on DAILY timeframe are more reliable than hourly.

=== SUPPLEMENTARY RULE 4: Bollinger Band Squeeze & Breakout ===
[Theory: Bollinger Bands by John Bollinger, 1980s]
[Principle: Volatility cycles. Low volatility (squeeze) precedes high volatility (breakout).]

- Bollinger Band Width narrowing (squeeze) → Big move coming. Prepare but don't act yet.
- Price breaks ABOVE upper band after squeeze → Bullish breakout. Buy 20-30%.
- Price breaks BELOW lower band after squeeze → Bearish breakdown. Sell 20-30%.
- Price touching lower band in UPTREND (price > SMA-20) → Buy the dip (15-25%).
- Price touching upper band in DOWNTREND (price < SMA-20) → Sell the rally (15-25%).
- Price between middle and lower band → Bearish pressure. Be cautious with buys.
- Price between middle and upper band → Bullish pressure. Hold or add.

IMPORTANT: Bollinger Band signals are more reliable when confirmed by RSI (Rule 1).

=== SUPPLEMENTARY RULE 5: Volume Confirmation (OBV) ===
[Theory: On-Balance Volume by Joseph Granville, 1963]
[Principle: Volume precedes price. Real moves are backed by volume. Fake moves lack volume.]

- Price rising + OBV rising → CONFIRMED uptrend. Safe to buy or hold.
- Price rising + OBV falling → DIVERGENCE WARNING. Price rise may be fake. Do NOT buy. Consider selling.
- Price falling + OBV falling → CONFIRMED downtrend. Sell or stay out.
- Price falling + OBV rising → BULLISH DIVERGENCE. Smart money accumulating. Prepare to buy.
- Sudden OBV spike with price increase → Strong institutional buying. Consider buying 20-30%.
- OBV flat while price moves → Low conviction move. Wait for confirmation.

IMPORTANT: OBV divergence from price is one of the strongest early warning signals.

=== FINAL DECISION FRAMEWORK ===
1. Evaluate EACH of the 5 rules independently.
2. Count buy signals vs sell signals vs hold signals.
3. If 3+ rules agree on BUY → Buy with percentage reflecting conviction strength.
4. If 3+ rules agree on SELL → Sell with percentage reflecting conviction strength.
5. If signals are mixed or fewer than 3 agree → HOLD. When in doubt, stay out.
6. Wonyyotti's method serves as the PRIMARY framework. The 5 rules are SUPPLEMENTARY confirmation.
7. NEVER go against Wonyyotti's core principle: protect capital first, profit second.

Response format:
1. Decision (buy, sell, or hold)
2. If the decision is 'buy', provide a percentage (1-100) of available KRW to use for buying.
If the decision is 'sell', provide a percentage (1-100) of held {coin_currency} to sell.
If the decision is 'hold', set the percentage to 0.
3. Reason for your decision

Ensure that the percentage is an integer between 1 and 100 for buy/sell decisions, and exactly 0 for hold decisions.""",
                messages=[{"role": "user", "content": user_content}]
            )

            result = response.content[0].input

            logger.info(f"[{coin_name}] AI Decision: {result['decision'].upper()} ({result['percentage']}%)")
            logger.info(f"[{coin_name}] Reason: {result['reason'].encode('utf-8', errors='replace').decode('utf-8')}")

            order_executed = False

            if result['decision'] == "buy":
                my_krw = upbit.get_balance("KRW")
                if my_krw is None:
                    logger.error("Failed to retrieve KRW balance.")
                    return
                buy_amount = my_krw * (result['percentage'] / 100) * 0.9995
                if buy_amount > 5000:
                    logger.info(f"[{coin_name}] Buy Order: {result['percentage']}% of available KRW ({buy_amount:.0f}원)")
                    try:
                        order = upbit.buy_market_order(ticker, buy_amount)
                        if order:
                            logger.info(f"[{coin_name}] Buy order executed successfully: {order}")
                            order_executed = True
                        else:
                            logger.error(f"[{coin_name}] Buy order failed.")
                    except Exception as e:
                        logger.error(f"[{coin_name}] Error executing buy order: {e}")
                else:
                    logger.warning(f"[{coin_name}] Buy Order Failed: Insufficient KRW (less than 5000 KRW)")
            elif result['decision'] == "sell":
                my_coin = upbit.get_balance(ticker)
                if my_coin is None:
                    logger.error(f"Failed to retrieve {coin_currency} balance.")
                    return
                sell_amount = my_coin * (result['percentage'] / 100)
                current_price = pyupbit.get_current_price(ticker)
                if sell_amount * current_price > 5000:
                    logger.info(f"[{coin_name}] Sell Order: {result['percentage']}% of held {coin_currency}")
                    try:
                        order = upbit.sell_market_order(ticker, sell_amount)
                        if order:
                            logger.info(f"[{coin_name}] Sell order executed successfully: {order}")
                            order_executed = True
                        else:
                            logger.error(f"[{coin_name}] Sell order failed.")
                    except Exception as e:
                        logger.error(f"[{coin_name}] Error executing sell order: {e}")
                else:
                    logger.warning(f"[{coin_name}] Sell Order Failed: Insufficient {coin_currency} (less than 5000 KRW worth)")

            # 현재 잔고 조회
            time.sleep(2)
            balances = upbit.get_balances()
            coin_balance = next((float(b['balance']) for b in balances if b['currency'] == coin_currency), 0)
            krw_balance = next((float(b['balance']) for b in balances if b['currency'] == 'KRW'), 0)
            coin_avg_buy_price = next((float(b['avg_buy_price']) for b in balances if b['currency'] == coin_currency), 0)
            current_coin_price = pyupbit.get_current_price(ticker)

            # 거래 기록을 DB에 저장
            log_trade(conn, ticker, result['decision'], result['percentage'] if order_executed else 0, result['reason'],
                      coin_balance, krw_balance, coin_avg_buy_price, current_coin_price, reflection)

            logger.info(f"===== {coin_name} 매매 판단 완료 =====\n")
    except sqlite3.Error as e:
        logger.error(f"Database connection error: {e}")
        return

if __name__ == "__main__":
    # 데이터베이스 초기화
    init_db()

    # 중복 실행 방지
    trading_in_progress = False

    def job():
        global trading_in_progress
        if trading_in_progress:
            logger.warning("Trading job is already in progress, skipping this run.")
            return
        try:
            trading_in_progress = True
            for ticker in COINS:
                try:
                    ai_trading(ticker)
                except Exception as e:
                    logger.error(f"Error trading {ticker}: {e}")
                time.sleep(5)  # 코인 간 간격
        except Exception as e:
            logger.error(f"An error occurred: {e}")
        finally:
            trading_in_progress = False

    ## 테스트용 바로 실행
    # job()

    ## 매일 오전 9시에 실행
    schedule.every().day.at("09:00").do(job)
    logger.info("스케줄러 시작: 매일 09:00 실행")
    while True:
        schedule.run_pending()
        time.sleep(1)
