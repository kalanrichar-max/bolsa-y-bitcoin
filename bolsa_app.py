from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import ta
import yfinance as yf

# Configuración en español
st.set_page_config(
    page_title="Panel de Bolsa y Cripto",
    layout="wide",
    initial_sidebar_state="expanded",
)

MESES_ES = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
    5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
    9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
}

def fecha_es(dt) -> str:
    d = pd.Timestamp(dt)
    return f"{d.day} de {MESES_ES[d.month]} de {d.year}"

hoy = datetime.now()
st.title("Panel de Análisis Técnico — Bolsa y Cripto")
st.caption(
    f"Hoy es **{fecha_es(hoy)}** · Datos gratuitos de Yahoo Finance · "
    "Herramienta informativa y educativa, no asesoramiento financiero."
)

# --- 1. BARRA LATERAL: ACTIVOS Y FAVORITOS ---
st.sidebar.header("1. Activos")

FAVORITOS = {
    "S&P 500 (SPY)": "SPY",
    "Semiconductores (SMH)": "SMH",
    "MSCI World (URTH)": "URTH",
    "Mercados Emergentes (EEM)": "EEM",
    "Bitcóin (BTC-USD)": "BTC-USD",
    "Nasdaq 100 (QQQ)": "QQQ",
    "Nvidia (NVDA)": "NVDA",
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Alfabeto (GOOGL)": "GOOGL",
    "Amazon (AMZN)": "AMZN",
    "Meta (META)": "META",
    "Tesla (TSLA)": "TSLA",
    "ASML (ASML)": "ASML",
    "IBEX 35 (^IBEX)": "^IBEX",
    "Banco Santander (SAN.MC)": "SAN.MC",
    "Iberdrola (IBE.MC)": "IBE.MC",
    "Inditex (ITX.MC)": "ITX.MC",
    "Oro (GC=F)": "GC=F",
    "Etereo (ETH-USD)": "ETH-USD",
    "Solana (SOL-USD)": "SOL-USD",
}

modo_activo = st.sidebar.radio(
    "Elegir desde:",
    ["Lista de conocidos", "Escribir otro código"],
)

if modo_activo == "Lista de conocidos":
    nombre_sel = st.sidebar.selectbox("Selecciona un activo:", list(FAVORITOS.keys()))
    ticker = FAVORITOS[nombre_sel]
else:
    ticker = (
        st.sidebar.text_input("Escribe otro código (ej. AMD, PLTR, REP.MC):", value="NVDA")
        .upper()
        .strip()
    )
    nombre_sel = ticker

# --- 2. TEMPORALIDAD Y RANGO ---
st.sidebar.header("2. Temporalidad y Rango")
intervalos = {
    "Diario (1D)": ("1d", "2y"),
    "Semanal (1S)": ("1wk", "5y"),
    "Mensual (1M)": ("1mo", "10y"),
    "Intradía (1H)": ("1h", "3mo"),
}
sel_tf = st.sidebar.selectbox("Temporalidad:", list(intervalos.keys()), index=0)
intervalo, periodo = intervalos[sel_tf]

# --- 3. INDICADORES ACTIVABLES ---
st.sidebar.header("3. Indicadores en el Gráfico")
show_ema200 = st.sidebar.checkbox("Media Móvil Exponencial 200", value=True)
show_ema50 = st.sidebar.checkbox("Media Móvil Exponencial 50", value=True)
show_sr = st.sidebar.checkbox("Soportes y Resistencias automáticos", value=True)
show_bb = st.sidebar.checkbox("Bandas de Bollinger (Volatilidad)", value=False)
show_vol = st.sidebar.checkbox("Volumen", value=True)
show_ao = st.sidebar.checkbox("Oscilador de Barras Verde/Rojo", value=True)
show_rsi = st.sidebar.checkbox("Índice de Fuerza Relativa (14)", value=True)
show_macd = st.sidebar.checkbox("Convergencia/Divergencia de Medias (12, 26, 9)", value=True)
show_adx = st.sidebar.checkbox("Fuerza de Tendencia (14) con +DI / -DI", value=True)

# --- CARGA DE DATOS ---
@st.cache_data(ttl=300)
def cargar_datos(simbolo: str, per: str, interv: str) -> pd.DataFrame:
    df = yf.download(simbolo, period=per, interval=interv, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df

df = cargar_datos(ticker, periodo, intervalo)

if df.empty or len(df) < 30:
    st.error(f"No se pudieron obtener suficientes datos para **{ticker}**. Comprueba que el código sea correcto.")
    st.stop()

# --- CÁLCULO DE INDICADORES ---
close = df["Close"].squeeze()
high = df["High"].squeeze()
low = df["Low"].squeeze()

df["EMA50"] = ta.trend.ema_indicator(close, window=50)
df["EMA200"] = ta.trend.ema_indicator(close, window=200)

bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
df["BB_H"] = bb.bollinger_hband()
df["BB_L"] = bb.bollinger_lband()

ao = ta.momentum.AwesomeOscillatorIndicator(high, low, window1=5, window2=34)
df["AO"] = ao.awesome_oscillator()

df["RSI"] = ta.momentum.rsi(close, window=14)

macd = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
df["MACD"] = macd.macd()
df["MACD_signal"] = macd.macd_signal()
df["MACD_diff"] = macd.macd_diff()

adx = ta.trend.ADXIndicator(high, low, close, window=14)
df["ADX"] = adx.adx()
df["+DI"] = adx.adx_pos()
df["-DI"] = adx.adx_neg()

ventana_sr = min(90, len(df))
resistencia_clave = float(df["High"].iloc[-ventana_sr:].max())
soporte_clave = float(df["Low"].iloc[-ventana_sr:].min())

ultimo = df.iloc[-1]
anterior = df.iloc[-2] if len(df) > 1 else ultimo
precio_actual = float(ultimo["Close"])
precio_prev = float(anterior["Close"])
var_pct = ((precio_actual - precio_prev) / precio_prev * 100) if precio_prev else 0.0

k1, k2, k3 = st.columns(3)
k1.metric("Activo", nombre_sel)
k2.metric("Último dato registrado", fecha_es(df.index[-1]))
k3.metric("Último cierre", f"{precio_actual:,.2f}", f"{var_pct:+.2f}%")

# --- GRÁFICO PRINCIPAL CON SUBPLOTS ---
filas = ["precio"]
if show_vol:
    filas.append("vol")
if show_ao:
    filas.append("ao")
if show_rsi:
    filas.append("rsi")
if show_macd:
    filas.append("macd")
if show_adx:
    filas.append("adx")

alturas = [0.45] + [0.55 / (len(filas) - 1)] * (len(filas) - 1) if len(filas) > 1 else [1.0]

titulos_sub = [f"{nombre_sel} — Precio ({sel_tf})"] + [
    {
        "vol": "Volumen",
        "ao": "Oscilador de Barras (Línea 0)",
        "rsi": "Fuerza Relativa (14)",
        "macd": "Convergencia/Divergencia",
        "adx": "Fuerza de Tendencia (+DI / -DI)",
    }[f]
    for f in filas[1:]
]

fig = make_subplots(
    rows=len(filas),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=alturas,
    subplot_titles=titulos_sub,
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Precio",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ),
    row=1,
    col=1,
)

if show_ema50:
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="Media 50", line=dict(color="#f59e0b", width=1.5)), row=1, col=1)
if show_ema200:
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA200"], name="Media 200", line=dict(color="#3b82f6", width=2)), row=1, col=1)
if show_bb:
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_H"], name="Banda superior", line=dict(color="rgba(168,85,247,0.6)", dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_L"], name="Banda inferior", line=dict(color="rgba(168,85,247,0.6)", dash="dot")), row=1, col=1)

if show_sr:
    fig.add_hline(y=resistencia_clave, line_dash="dash", line_color="#ef5350", annotation_text=f"Techo: {resistencia_clave:.2f}", row=1, col=1)
    fig.add_hline(y=soporte_clave, line_dash="dash", line_color="#26a69a", annotation_text=f"Suelo: {soporte_clave:.2f}", row=1, col=1)

idx_fila = 2
if show_vol:
    colores_vol = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colores_vol, name="Volumen"), row=idx_fila, col=1)
    idx_fila += 1

if show_ao:
    ao_vals = df["AO"].fillna(0)
    colores_ao = ["#26a69a" if i == 0 or v >= ao_vals.iloc[i - 1] else "#ef5350" for i, v in enumerate(ao_vals)]
    fig.add_trace(go.Bar(x=df.index, y=ao_vals, marker_color=colores_ao, name="Oscilador"), row=idx_fila, col=1)
    fig.add_hline(y=0, line_color="white", line_width=1, row=idx_fila, col=1)
    idx_fila += 1

if show_rsi:
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="Fuerza Relativa", line=dict(color="#a855f7", width=1.5)), row=idx_fila, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=idx_fila, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=idx_fila, col=1)
    idx_fila += 1

if show_macd:
    colores_macd = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_diff"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_diff"], marker_color=colores_macd, name="Histograma"), row=idx_fila, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="Línea rápida", line=dict(color="#3b82f6", width=1.2)), row=idx_fila, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Línea señal", line=dict(color="#f59e0b", width=1.2)), row=idx_fila, col=1)
    idx_fila += 1

if show_adx:
    fig.add_trace(go.Scatter(x=df.index, y=df["ADX"], name="Fuerza tendencia", line=dict(color="#facc15", width=1.8)), row=idx_fila, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["+DI"], name="+DI", line=dict(color="#26a69a", width=1)), row=idx_fila, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["-DI"], name="-DI", line=dict(color="#ef5350", width=1)), row=idx_fila, col=1)
    fig.add_hline(y=25, line_dash="dot", line_color="gray", row=idx_fila, col=1)

fig.update_layout(
    template="plotly_dark",
    height=320 + 180 * len(filas),
    xaxis_rangeslider_visible=False,
    showlegend=False,
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis_title="Fecha",
)

st.plotly_chart(fig, use_container_width=True)

# --- RESUMEN POR INDICADOR ---
vol_actual = float(ultimo["Volume"])
vol_media = float(df["Volume"].tail(20).mean()) if len(df) >= 20 else vol_actual
rsi_actual = float(ultimo["RSI"]) if pd.notna(ultimo["RSI"]) else 50.0
adx_actual = float(ultimo["ADX"]) if pd.notna(ultimo["ADX"]) else 0.0
di_pos = float(ultimo["+DI"]) if pd.notna(ultimo["+DI"]) else 0.0
di_neg = float(ultimo["-DI"]) if pd.notna(ultimo["-DI"]) else 0.0
ema50_actual = float(ultimo["EMA50"]) if pd.notna(ultimo["EMA50"]) else precio_actual
ema200_actual = float(ultimo["EMA200"]) if pd.notna(ultimo["EMA200"]) else precio_actual
bb_h = float(ultimo["BB_H"]) if pd.notna(ultimo["BB_H"]) else precio_actual
bb_l = float(ultimo["BB_L"]) if pd.notna(ultimo["BB_L"]) else precio_actual
ao_actual = float(ultimo["AO"]) if pd.notna(ultimo["AO"]) else 0.0
ao_prev = float(anterior["AO"]) if pd.notna(anterior["AO"]) else 0.0
macd_val = float(ultimo["MACD"]) if pd.notna(ultimo["MACD"]) else 0.0
macd_sig = float(ultimo["MACD_signal"]) if pd.notna(ultimo["MACD_signal"]) else 0.0
macd_hist = float(ultimo["MACD_diff"]) if pd.notna(ultimo["MACD_diff"]) else 0.0

def tarjeta_indicador(titulo, estado_facil, explicacion_facil, dato_tecnico, tono="info"):
    with st.container(border=True):
        col_a, col_b = st.columns([2.3, 1.2])
        with col_a:
            st.markdown(f"### {titulo} — **{estado_facil}**")
            st.write(explicacion_facil)
        with col_b:
            st.caption("Lectura técnica")
            st.code(dato_tecnico, language=None)
        if tono == "ok":
            st.caption("Contexto orientativo: apoyo o impulso favorable para valorar aportaciones escalonadas.")
        elif tono == "warn":
            st.caption("Contexto orientativo: zona de cautela, cansancio o posible techo.")

st.divider()
st.subheader("Qué significa cada señal ahora mismo")
modo_lectura = st.radio("Nivel de detalle:", ["Fácil (para todos)", "Técnico + Fácil"], horizontal=True)

votos_favor = votos_cautela = votos_neutro = pistas_suelo = pistas_techo = 0
dist_sop = ((precio_actual - soporte_clave) / precio_actual) * 100
dist_res = ((resistencia_clave - precio_actual) / precio_actual) * 100
ratio_vol = vol_actual / vol_media if vol_media > 0 else 1.0

if show_ema200 or show_ema50:
    if precio_actual > ema200_actual and ema50_actual > ema200_actual:
        estado, facil, tono = "Tendencia alcista sana", "Va por encima de la media larga y la media media apoya por debajo.", "ok"
        votos_favor += 1
    elif precio_actual < ema200_actual:
        estado, facil, tono = "Debajo de la media larga (cautela)", "Por debajo de la referencia de largo plazo; los rebotes suelen frenar ahí.", "warn"
        votos_cautela += 1
    else:
        estado, facil, tono = "Zona de transición", "Cerca de la media larga, sin ventaja clara.", "info"
        votos_neutro += 1
    tec = f"Precio: {precio_actual:.2f}\nMedia 50: {ema50_actual:.2f}\nMedia 200: {ema200_actual:.2f}"
    tarjeta_indicador("Medias Móviles (50 / 200)", estado, facil, tec if modo_lectura == "Técnico + Fácil" else f"Media 200: {ema200_actual:.2f}", tono)

if show_sr:
    if dist_res < 3:
        estado, facil, tono = "Pegado a un techo", "Cerca de una zona donde antes frenaron las subidas.", "warn"
        votos_cautela += 1
        pistas_techo += 1
    elif dist_sop < 3:
        estado, facil, tono = "Pegado a un suelo", "Cerca de un apoyo previo; vigilar rebote o rotura.", "ok"
        votos_favor += 1
        pistas_suelo += 1
    else:
        estado, facil, tono = "Entre suelo y techo", "Con margen por arriba y por abajo.", "info"
        votos_neutro += 1
    tec = f"Suelo: {soporte_clave:.2f} (-{dist_sop:.1f}%)\nTecho: {resistencia_clave:.2f} (+{dist_res:.1f}%)"
    tarjeta_indicador("Soportes y Resistencias", estado, facil, tec if modo_lectura == "Técnico + Fácil" else f"Suelo {soporte_clave:.2f} | Techo {resistencia_clave:.2f}", tono)

if show_vol:
    if ratio_vol >= 1.3:
        estado, facil, tono = "Actividad alta", "Entra o sale bastante más dinero de lo habitual; da más peso al movimiento.", "ok"
        votos_favor += 1
    elif ratio_vol <= 0.7:
        estado, facil, tono = "Volumen flojo", "Poca participación; cuidado con rupturas sin fuerza.", "warn"
        votos_cautela += 1
    else:
        estado, facil, tono = "Volumen normal", "Sin picos fuera de lo común.", "info"
        votos_neutro += 1
    tarjeta_indicador("Volumen", estado, facil, f"Relación: {ratio_vol:.2f}x media de 20", tono)

if show_ao:
    sube = ao_actual >= ao_prev
    if ao_actual > 0 and sube:
        estado, facil, tono = "Alcista y acelerando", "Barras sobre cero y creciendo: el impulso va a favor.", "ok"
        votos_favor += 1
    elif ao_actual > 0 and not sube:
        estado, facil, tono = "Alcista pero frenando", "Sigue sobre cero, pero perdiendo ritmo (pista de posible techo).", "warn"
        votos_cautela += 1
        pistas_techo += 1
    elif ao_actual < 0 and not sube:
        estado, facil, tono = "Bajista y apretando", "Bajo cero y empeorando; conviene no precipitarse.", "warn"
        votos_cautela += 1
    else:
        estado, facil, tono = "Bajo cero pero rebotando", "Aflojan las ventas; vigilar posible suelo o acumulación.", "ok"
        votos_favor += 1
        pistas_suelo += 1
    tarjeta_indicador("Oscilador de Barras", estado, facil, f"Valor: {ao_actual:.2f} (previo {ao_prev:.2f})", tono)

if show_rsi:
    if rsi_actual >= 70:
        estado, facil, tono = "Sobrecomprado", "Subida rápida; más riesgo de pausa o recorte.", "warn"
        votos_cautela += 1
        pistas_techo += 1
    elif rsi_actual <= 30:
        estado, facil, tono = "Sobrevendido", "Castigo fuerte; zona clásica para vigilar rebotes o compras escalonadas.", "ok"
        votos_favor += 1
        pistas_suelo += 1
    else:
        estado, facil, tono = "Equilibrado", "Zona intermedia sin extremos.", "info"
        votos_neutro += 1
    tarjeta_indicador("Fuerza Relativa (14)", estado, facil, f"Nivel: {rsi_actual:.1f}", tono)

if show_macd:
    if macd_val > macd_sig and macd_hist > 0:
        estado, facil, tono = "Impulso alcista", "Línea rápida sobre señal e histograma positivo.", "ok"
        votos_favor += 1
    elif macd_val < macd_sig and macd_hist < 0:
        estado, facil, tono = "Impulso bajista", "Predomina la debilidad.", "warn"
        votos_cautela += 1
    else:
        estado, facil, tono = "Cambio de ritmo", "Líneas muy juntas o cruzándose; esperar confirmación.", "info"
        votos_neutro += 1
    tarjeta_indicador("Convergencia / Divergencia", estado, facil, f"Línea: {macd_val:.2f} | Hist.: {macd_hist:.2f}", tono)

if show_adx:
    dir_txt = "+DI manda (alcista)" if di_pos > di_neg else "-DI manda (bajista)"
    if adx_actual < 20:
        estado, facil, tono = "Sin tendencia clara", "Mercado lateral o enredado (posible rango o acumulación).", "info"
        votos_neutro += 1
    elif adx_actual < 40:
        estado, facil, tono = f"Tendencia firme ({dir_txt})", "Rumbo definido.", "ok" if di_pos > di_neg else "warn"
        if di_pos > di_neg:
            votos_favor += 1
        else:
            votos_cautela += 1
    else:
        estado, facil, tono = f"Tendencia muy fuerte ({dir_txt})", "Movimiento muy potente; ojo a frenazos.", "warn"
        votos_cautela += 1
    info_tec = f"Fuerza: {adx_actual:.1f} | +DI {di_pos:.1f} / -DI {di_neg:.1f}"
    tarjeta_indicador("Fuerza de Tendencia", estado, facil, info_tec, tono)

if show_bb:
    if precio_actual >= bb_h:
        estado, facil, tono = "Borde superior", "Estirado por arriba.", "warn"
        votos_cautela += 1
        pistas_techo += 1
    elif precio_actual <= bb_l:
        estado, facil, tono = "Borde inferior", "Estirado por abajo; vigilar zona de rebote.", "ok"
        votos_favor += 1
        pistas_suelo += 1
    else:
        estado, facil, tono = "Dentro del canal", "Volatilidad habitual.", "info"
        votos_neutro += 1
    tarjeta_indicador("Bandas de Bollinger", estado, facil, f"Inf.: {bb_l:.2f} | Sup.: {bb_h:.2f}", tono)

# --- SEMÁFORO Y EXPLICACIÓN FINAL EXTENSA ---
st.divider()
st.subheader("Semáforo general y lectura final completa")

# Semáforo de 3 luces
if precio_actual > ema200_actual and di_pos >= di_neg:
    sem_tendencia = ("VERDE", "Alcista", "El precio respeta la referencia larga y el lado comprador manda.")
elif precio_actual < ema200_actual and di_neg > di_pos:
    sem_tendencia = ("ROJO", "Bajista", "Por debajo de la referencia larga con presión vendedora dominante.")
else:
    sem_tendencia = ("AMARILLO", "Equilibrada / Transición", "Sin ventaja limpia; el mercado está dudando o cambiando de fase.")

impulso_ok = (macd_hist > 0 and ao_actual >= ao_prev)
impulso_mal = (macd_hist < 0 and ao_actual < ao_prev)
if impulso_ok and 30 < rsi_actual < 70:
    sem_ritmo = ("VERDE", "Impulso sano", "Acompaña el movimiento sin estar disparado.")
elif impulso_mal or rsi_actual >= 70:
    sem_ritmo = ("ROJO", "Fatiga / Presión", "Hay freno, exceso de subida o debilidad en el ritmo.")
else:
    sem_ritmo = ("AMARILLO", "Ritmo mixto", "Señales divididas entre osciladores; conviene esperar.")

if pistas_suelo >= 2 and pistas_suelo > pistas_techo:
    sem_confirmacion = ("VERDE", "Posible confirmación de suelo", "Varias pistas apuntan a apoyo o acumulación.")
elif pistas_techo >= 2 and pistas_techo > pistas_suelo:
    sem_confirmacion = ("ROJO", "Posible confirmación de altos / techo", "Varias pistas sugieren agotamiento o resistencia cercana.")
else:
    sem_confirmacion = ("AMARILLO", "No hay confirmación clara", "Falta consenso entre soportes, resistencias y extremos.")

s1, s2, s3 = st.columns(3)
for col, etiqueta, (color, estado_s, desc_s) in [
    (s1, "Tendencia", sem_tendencia),
    (s2, "Ritmo y equilibrio", sem_ritmo),
    (s3, "Confirmación de tramo", sem_confirmacion),
]:
    with col.container(border=True):
        icono = "🟢" if color == "VERDE" else ("🟡" if color == "AMARILLO" else "🔴")
        st.markdown(f"### {icono} {etiqueta}: **{color}**")
        st.markdown(f"**{estado_s}**")
        st.caption(desc_s)

# Determinar veredicto principal
if pistas_suelo >= 2 and pistas_suelo > pistas_techo:
    veredicto_corto = "CONFIRMACIÓN ORIENTATIVA DE SUELO / ZONA DE ACUMULACIÓN"
    nivel_alerta = "success"
elif pistas_techo >= 2 and pistas_techo > pistas_suelo:
    veredicto_corto = "CONFIRMACIÓN ORIENTATIVA DE ALTOS / PRECAUCIÓN POR POSIBLE TECHO"
    nivel_alerta = "warning"
elif votos_cautela > votos_favor + 1 and precio_actual < ema200_actual:
    veredicto_corto = "TENDENCIA BAJISTA / PRECAUCIÓN (SIN CONFIRMACIÓN DE SUELO)"
    nivel_alerta = "error"
elif votos_favor > votos_cautela + 1 and precio_actual > ema200_actual:
    veredicto_corto = "TENDENCIA ALCISTA SANA / CONTEXTO FAVORABLE PARA APORTAR CON PAUTA"
    nivel_alerta = "success"
else:
    veredicto_corto = "NO HAY CONFIRMACIÓN CLARA / MERCADO EQUILIBRADO O EN TRANSICIÓN"
    nivel_alerta = "info"

if nivel_alerta == "success":
    st.success(f"**Propuesta del panel:** {veredicto_corto}")
elif nivel_alerta == "warning":
    st.warning(f"**Propuesta del panel:** {veredicto_corto}")
elif nivel_alerta == "error":
    st.error(f"**Propuesta del panel:** {veredicto_corto}")
else:
    st.info(f"**Propuesta del panel:** {veredicto_corto}")

explicacion_facil_larga = (
    f"Si miramos **{nombre_sel}** en temporalidad **{sel_tf}** (último cierre en **{precio_actual:,.2f}**), "
    f"el gráfico nos cuenta una historia de **{sem_tendencia[1].lower()}**. "
    f"El suelo reciente más cercano está en **{soporte_clave:,.2f}** (a un {dist_sop:.1f}% por debajo) y el techo "
    f"en **{resistencia_clave:,.2f}** (a un {dist_res:.1f}% por encima), por lo que el margen no es infinito en ninguna dirección. "
    f"En cuanto a los votos de las herramientas activas, hay **{votos_favor} a favor**, **{votos_cautela} de cautela** y "
    f"**{votos_neutro} neutrales**, con **{pistas_suelo} pistas de suelo** y **{pistas_techo} pistas de techo**. "
    f"Para alguien que hace aportaciones periódicas sin intentar adivinar el minuto exacto: cuando el semáforo está en "
    f"**{sem_confirmacion[0]}**, lo más sensato es **{veredicto_corto.lower()}**. Si no hay confirmación limpia, conviene "
    f"evitar compras grandes de golpe, repartir el dinero en tramos y esperar a que el precio demuestre si aguanta el suelo "
    f"o rompe el techo con volumen."
)

explicacion_tecnica_larga = (
    f"Lectura técnica consolidada: precio en **{precio_actual:.2f}** frente a media de 50 (**{ema50_actual:.2f}**) y "
    f"media de 200 (**{ema200_actual:.2f}**). La fuerza direccional marca un nivel de **{adx_actual:.1f}** con "
    f"**+DI {di_pos:.1f}** frente a **-DI {di_neg:.1f}**. El impulso de corto plazo muestra fuerza relativa en "
    f"**{rsi_actual:.1f}**, convergencia/divergencia en **{macd_val:.2f}** (histograma **{macd_hist:.2f}**) y oscilador "
    f"de barras en **{ao_actual:.2f}** (previo **{ao_prev:.2f}**). El volumen relativo se sitúa en **{ratio_vol:.2f}x** "
    f"sobre su media de 20 periodos, y las bandas de volatilidad delimitan un rango entre **{bb_l:.2f}** y **{bb_h:.2f}**. "
    f"En conjunto, la confluencia de estructura, amplitud hacia resistencias/soportes y momentum sugiere "
    f"**{veredicto_corto.lower()}**, subordinada siempre a confirmación de cierre en la temporalidad elegida."
)

with st.container(border=True):
    st.markdown("### Explicación final para quien no entiende (lenguaje sencillo)")
    st.write(explicacion_facil_larga)
    st.markdown("### Explicación final técnica (resumen de métricas y estructura)")
    st.write(explicacion_tecnica_larga)

with st.expander("Chuleta rápida (Fácil vs. Técnico)"):
    st.markdown(
        """
        * **Medias 50 / 200:** *Fácil:* fondo del mercado. *Técnico:* medias exponenciales de 50 y 200 periodos.
        * **Soportes y resistencias:** *Fácil:* suelos de apoyo y techos donde suele frenar. *Técnico:* mínimos y máximos recientes.
        * **Volumen:** *Fácil:* participación real. *Técnico:* volumen actual frente a la media de 20 periodos.
        * **Oscilador de barras:** *Fácil:* ritmo del impulso. *Técnico:* diferencia entre medias simples de 5 y 34.
        * **Fuerza relativa (14):** *Fácil:* exceso de prisas o castigo. *Técnico:* oscilador de 0 a 100 (zonas 30 y 70).
        * **Convergencia / divergencia:** *Fácil:* cambio de marcha. *Técnico:* medias 12/26, señal 9 e histograma.
        * **Fuerza de tendencia (+DI / -DI):** *Fácil:* fuerza de tendencia (no indica dirección por sí sola). *Técnico:* indicador direccional (>25 suele marcar tendencia).
        * **Bandas de Bollinger:** *Fácil:* canal normal de volatilidad. *Técnico:* media de 20 ± 2 desviaciones estándar.
        """
    )

# --- COMPARATIVA GRÁFICA DE FAVORITOS ---
st.divider()
st.subheader("Vista rápida de favoritos (rendimiento normalizado)")
tickers_fav = ["SPY", "SMH", "URTH", "EEM", "BTC-USD"]
if ticker not in tickers_fav:
    tickers_fav.append(ticker)

df_comp = yf.download(tickers_fav, period="6mo", interval="1d", progress=False)["Close"]
if isinstance(df_comp, pd.Series):
    df_comp = df_comp.to_frame(name=ticker)
df_comp = df_comp.dropna(how="all")

if not df_comp.empty:
    norm = (df_comp / df_comp.ffill().bfill().iloc[0] - 1) * 100
    fig_fav = go.Figure()
    inv_map = {v: k for k, v in FAVORITOS.items()}
    for col in norm.columns:
        fig_fav.add_trace(go.Scatter(x=norm.index, y=norm[col], name=inv_map.get(col, col), mode="lines"))
    fig_fav.update_layout(
        template="plotly_dark",
        xaxis_title="Fecha",
        yaxis_title="Variación acumulada (%)",
        height=360,
        hovermode="x unified",
    )
    st.plotly_chart(fig_fav, use_container_width=True)

# --- CICLOS DE 4 AÑOS DE BITCÓIN ---
st.divider()
st.subheader("Ciclos de 4 años de bitcóin (tiempos, techos y suelos)")

halvings = [
    ("Ciclo 1 (2012)", pd.Timestamp("2012-11-28"), "#94a3b8"),
    ("Ciclo 2 (2016)", pd.Timestamp("2016-07-09"), "#38bdf8"),
    ("Ciclo 3 (2020)", pd.Timestamp("2020-05-11"), "#f59e0b"),
    ("Ciclo 4 (2024 — Actual)", pd.Timestamp("2024-04-20"), "#22c55e"),
    ("Próximo estimado (2028)", pd.Timestamp("2028-04-15"), "#a855f7"),
]

fig_gantt = go.Figure()
hoy_ts = pd.Timestamp(hoy)
for nombre, inicio, color in halvings:
    fin = inicio + pd.Timedelta(days=4 * 365)
    fig_gantt.add_trace(
        go.Bar(
            x=[(fin - inicio).days],
            y=[nombre],
            base=[inicio],
            orientation="h",
            marker_color=color,
            name=nombre,
            hovertemplate=f"{nombre}<br>Inicio: %{{base|%d/%m/%Y}}<br>Ventana de 4 años<extra></extra>",
        )
    )
fig_gantt.add_vline(x=hoy_ts, line_dash="dash", line_color="#ef5350", annotation_text=f"Hoy: {fecha_es(hoy_ts)}")
fig_gantt.update_layout(
    template="plotly_dark",
    barmode="overlay",
    showlegend=False,
    xaxis_title="Línea temporal (años)",
    height=260,
    margin=dict(l=20, r=20, t=30, b=20),
)
st.plotly_chart(fig_gantt, use_container_width=True)

btc_hist = cargar_datos("BTC-USD", "max", "1wk")
if not btc_hist.empty:
    fig_c = go.Figure()
    for etiqueta, fecha_inicio, color in halvings[:-1]:
        sub = btc_hist[btc_hist.index >= fecha_inicio].copy()
        if len(sub) > 1:
            meses = (sub.index - sub.index[0]).days / 30.44
            rend = ((sub["Close"] / sub["Close"].iloc[0]) - 1) * 100
            mask = meses <= 48
            fig_c.add_trace(
                go.Scatter(
                    x=meses[mask],
                    y=rend[mask],
                    name=etiqueta,
                    mode="lines",
                    line=dict(color=color, width=3 if "Actual" in etiqueta else 1.8),
                )
            )
    dias_actual = (hoy_ts - pd.Timestamp("2024-04-20")).days / 30.44
    fig_c.add_vline(x=dias_actual, line_dash="dot", line_color="#ef5350", annotation_text=f"Mes {dias_actual:.0f} (hoy)")
    fig_c.update_layout(
        template="plotly_dark",
        xaxis_title="Meses desde el recorte de emisión (ventana de 48 meses)",
        yaxis_title="Rendimiento acumulado (%)",
        height=400,
        hovermode="x unified",
    )
    st.plotly_chart(fig_c, use_container_width=True)

tabla_ciclos = pd.DataFrame(
    [
        {"Ciclo": "1.º (2012–2015)", "Recorte": "28 nov 2012", "Recorte a techo": "~12 meses", "Techo aprox.": "Dic 2013", "Bajada (techo a suelo)": "~12 meses", "Suelo y caída": "Ene 2015 (~-85 %)"},
        {"Ciclo": "2.º (2016–2018)", "Recorte": "9 jul 2016", "Recorte a techo": "~17–18 meses", "Techo aprox.": "Dic 2017", "Bajada (techo a suelo)": "~12 meses", "Suelo y caída": "Dic 2018 (~-84 %)"},
        {"Ciclo": "3.º (2020–2022)", "Recorte": "11 may 2020", "Recorte a techo": "~18 meses", "Techo aprox.": "Nov 2021", "Bajada (techo a suelo)": "~13 meses", "Suelo y caída": "Nov 2022 (~-77 %)"},
        {"Ciclo": "4.º (2024–actual)", "Recorte": "20 abr 2024", "Recorte a techo": "~17–18 meses", "Techo aprox.": "Oct 2025", "Bajada (techo a suelo)": "En curso", "Suelo y caída": "Sin cerrar; caídas en 2026"},
    ]
)
st.dataframe(tabla_ciclos, use_container_width=True, hide_index=True)

st.markdown(
    """
    * **Diferencias clave entre ciclos:** en los primeros ciclos el gran empujón llegaba casi siempre tras el recorte; en 2024 hubo un adelanto importante antes del recorte, aunque el techo principal siguió cayendo dentro de la ventana habitual de algo más de un año.
    * **Rendimientos y caídas:** cada ciclo ha multiplicado menos que el anterior, y las bajadas de techo a suelo han rondado los **12–13 meses** en los ciclos cerrados.
    * **Lectura práctica para aportar:** evitar compras fuertes cuando el ciclo ya lleva más de un año subiendo con euforia y escalonar tramos en caídas largas cuando aparecen señales de agotamiento vendedor.
    """
)

# --- CALCULADORA DE APORTACIONES / PROMEDIADO ---
st.divider()
st.subheader("Simulador rápido de promediado")
c_a, c_b, c_c = st.columns(3)
participaciones = c_a.number_input("Unidades actuales", min_value=0.0, value=10.0, step=0.5)
precio_medio = c_b.number_input("Precio medio actual", min_value=0.01, value=round(precio_actual, 2), step=1.0)
aporte_extra = c_c.number_input("Aporte adicional (€)", min_value=0.0, value=500.0, step=50.0)

precio_compra = st.slider(
    "Precio estimado de compra (ej. suelo)",
    min_value=round(soporte_clave * 0.8, 2),
    max_value=round(resistencia_clave * 1.1, 2),
    value=round(min(precio_actual, soporte_clave if soporte_clave > 0 else precio_actual), 2),
)

if precio_compra > 0:
    nuevas_uds = aporte_extra / precio_compra
    total_uds = participaciones + nuevas_uds
    coste_total = (participaciones * precio_medio) + aporte_extra
    nuevo_pm = coste_total / total_uds if total_uds > 0 else precio_medio
    diff_pm = ((nuevo_pm - precio_medio) / precio_medio) * 100 if precio_medio > 0 else 0.0

    r1, r2, r3 = st.columns(3)
    r1.metric("Nuevo precio medio", f"{nuevo_pm:,.2f}", f"{diff_pm:+.2f}%")
    r2.metric("Unidades añadidas", f"{nuevas_uds:,.4f}")
    r3.metric("Total unidades", f"{total_uds:,.4f}")