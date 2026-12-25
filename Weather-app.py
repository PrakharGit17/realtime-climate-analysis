import datetime as dt
import os

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Real-Time Climate Analysis", layout="wide")


def get_secret(name: str) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name)


API_KEY = get_secret("OPENWEATHER_API_KEY")
AQI_TOKEN = get_secret("AQICN_TOKEN")

BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
FORECAST_URL = "https://api.openweathermap.org/data/3.0/onecall"

st.markdown(
    """
    <style>
        .main { background-color: #f4f4f4; }
        h1 { color: #ff6600; }
        .stButton>button { background-color: #ff6600; color: white; border-radius: 10px; }
        .stMetric { font-size: 1.2em; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Weather Dashboard")
st.sidebar.markdown("Enter a city name to fetch real-time weather data.")
city = st.sidebar.text_input("Enter City Name").strip()
comparison_city = st.sidebar.text_input("Compare with City (Optional)").strip()


@st.cache_data(ttl=900, show_spinner=False)
def get_coordinates(city_name: str, api_key: str):
    response = requests.get(
        GEO_URL,
        params={"q": city_name, "limit": 1, "appid": api_key},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    if isinstance(data, list) and data:
        return data[0].get("lat"), data[0].get("lon")
    return None, None


@st.cache_data(ttl=600, show_spinner=False)
def fetch_current_weather(city_name: str, api_key: str):
    response = requests.get(
        BASE_URL,
        params={"q": city_name, "appid": api_key, "units": "metric"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_forecast(lat: float, lon: float, api_key: str):
    response = requests.get(
        FORECAST_URL,
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_aqi(city_name: str, token: str):
    response = requests.get(
        f"https://api.waqi.info/feed/{city_name}/",
        params={"token": token},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def aqi_category(aqi_value: float) -> str:
    if aqi_value <= 50:
        return "Good"
    if aqi_value <= 100:
        return "Moderate"
    if aqi_value <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi_value <= 200:
        return "Unhealthy"
    if aqi_value <= 300:
        return "Very Unhealthy"
    return "Hazardous"


if st.sidebar.button("Fetch Weather"):
    if not API_KEY:
        st.error("Missing OPENWEATHER_API_KEY. Add it to .streamlit/secrets.toml or environment variables.")
        st.stop()
    if not city:
        st.warning("Please enter a city name.")
        st.stop()

    try:
        lat, lon = get_coordinates(city, API_KEY)
        if lat is None or lon is None:
            st.error("Unable to get location coordinates for the primary city.")
            st.stop()

        weather_data = fetch_current_weather(city, API_KEY)
        forecast_data = fetch_forecast(lat, lon, API_KEY)

        main = weather_data.get("main") or {}
        weather_list = weather_data.get("weather") or [{}]
        wind_data = weather_data.get("wind") or {}

        temp_c = float(main.get("temp", 0.0))
        feels_like_c = float(main.get("feels_like", temp_c))
        humidity = main.get("humidity", "N/A")
        wind_speed = wind_data.get("speed", "N/A")
        description = str(weather_list[0].get("description", "N/A")).capitalize()

        st.title(f"{city} Weather Report")
        st.subheader("Weather Description")
        st.write(
            f"Current conditions in {city}: {description}. Temperature is {temp_c:.2f} C "
            f"(feels like {feels_like_c:.2f} C), humidity is {humidity}%, and wind speed is {wind_speed} m/s."
        )

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Temperature", f"{temp_c:.2f} C")
            st.metric("Humidity", f"{humidity}%")
        with col2:
            st.metric("Feels Like", f"{feels_like_c:.2f} C")
            st.metric("Wind Speed", f"{wind_speed} m/s")

        with st.expander("Weather Map"):
            weather_map = folium.Map(location=[lat, lon], zoom_start=8)
            folium.Marker(
                [lat, lon],
                tooltip=f"{city} Weather",
                popup=f"{description}, {temp_c:.2f} C",
            ).add_to(weather_map)

            for layer_name, layer_code in [
                ("Temperature Overlay", "temp_new"),
                ("Cloud Cover", "clouds_new"),
                ("Precipitation Overlay", "precipitation_new"),
                ("Wind Speed Overlay", "wind_new"),
            ]:
                folium.TileLayer(
                    tiles=f"https://tile.openweathermap.org/map/{layer_code}/{{z}}/{{x}}/{{y}}.png?appid={API_KEY}",
                    attr="OpenWeatherMap",
                    name=layer_name,
                ).add_to(weather_map)

            folium.LayerControl().add_to(weather_map)
            st.components.v1.html(weather_map._repr_html_(), height=480)

        tab1, tab2, tab3 = st.tabs(["Climate Forecast", "Data Analysis", "Comparison Mode"])

        daily = forecast_data.get("daily") or []
        df_forecast = pd.DataFrame()
        if daily:
            df_forecast = pd.DataFrame(
                {
                    "Date": [
                        dt.datetime.fromtimestamp(day["dt"], tz=dt.timezone.utc).strftime("%Y-%m-%d")
                        for day in daily
                    ],
                    "Temperature (C)": [day["temp"]["day"] for day in daily],
                    "Humidity (%)": [day["humidity"] for day in daily],
                    "Wind Speed (m/s)": [day["wind_speed"] for day in daily],
                }
            )

        with tab1:
            if not df_forecast.empty:
                st.plotly_chart(
                    px.line(df_forecast, x="Date", y="Temperature (C)", title="Temperature Forecast"),
                    use_container_width=True,
                )

                temps = df_forecast["Temperature (C)"].to_numpy(dtype=float)
                x_idx = np.arange(len(temps)).reshape(-1, 1)
                model = LinearRegression().fit(x_idx, temps)
                future_idx = np.arange(len(temps), len(temps) + 3).reshape(-1, 1)
                preds = model.predict(future_idx)

                st.subheader("Predicted Temperature for Next 3 Days (Linear Baseline)")
                for i, val in enumerate(preds, start=1):
                    st.write(f"Day {i}: {val:.2f} C")

                st.plotly_chart(
                    px.line(df_forecast, x="Date", y="Humidity (%)", title="Humidity Forecast"),
                    use_container_width=True,
                )
                st.plotly_chart(
                    px.line(df_forecast, x="Date", y="Wind Speed (m/s)", title="Wind Speed Forecast"),
                    use_container_width=True,
                )

            if AQI_TOKEN:
                aqi_resp = fetch_aqi(city, AQI_TOKEN)
                if aqi_resp.get("status") == "ok":
                    aqi_data = aqi_resp.get("data") or {}
                    aqi_raw = aqi_data.get("aqi")
                    dominant = str(aqi_data.get("dominentpol", "N/A")).upper()
                    st.subheader("Air Quality Index (AQI)")
                    st.metric("AQI Level", str(aqi_raw))
                    st.write(f"**Dominant Pollutant:** {dominant}")
                    try:
                        st.write(f"**Air Quality Status:** {aqi_category(float(aqi_raw))}")
                    except (TypeError, ValueError):
                        pass

                    aqi_map = folium.Map(location=[lat, lon], zoom_start=11, control_scale=True)
                    folium.TileLayer(
                        tiles="https://tiles.aqicn.org/tiles/usepa-aqi/{z}/{x}/{y}.png",
                        attr="AQICN",
                        name="Air Quality Index",
                        overlay=True,
                        control=True,
                    ).add_to(aqi_map)
                    folium.Marker(
                        [lat, lon],
                        popup=f"City: {city} | AQI: {aqi_raw} | Dominant: {dominant}",
                    ).add_to(aqi_map)
                    st.components.v1.html(aqi_map._repr_html_(), height=460)

                    iaqi = aqi_data.get("iaqi") or {}
                    pollutants = {k.upper(): v["v"] for k, v in iaqi.items() if isinstance(v, dict) and "v" in v}
                    if pollutants:
                        df_aqi = pd.DataFrame(pollutants.items(), columns=["Pollutant", "Value"])
                        st.plotly_chart(
                            px.bar(df_aqi, x="Pollutant", y="Value", title="Air Pollutant Levels"),
                            use_container_width=True,
                        )
            else:
                st.info("Set AQICN_TOKEN to enable live AQI metrics and pollutant charts.")

        with tab2:
            st.subheader("Weather Data Analysis")
            if not df_forecast.empty:
                temp_matrix = df_forecast["Temperature (C)"].to_numpy().reshape(-1, 1)
                st.plotly_chart(
                    px.imshow(
                        temp_matrix,
                        color_continuous_scale="Viridis",
                        title="Heatmap of Temperature Variations",
                    ),
                    use_container_width=True,
                )
                st.plotly_chart(
                    px.histogram(df_forecast, x="Temperature (C)", nbins=10, title="Temperature Distribution"),
                    use_container_width=True,
                )
                corr = df_forecast.drop(columns=["Date"]).corr()
                st.plotly_chart(
                    px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", title="Correlation Heatmap"),
                    use_container_width=True,
                )
                st.plotly_chart(
                    px.scatter(
                        df_forecast,
                        x="Temperature (C)",
                        y="Humidity (%)",
                        trendline="ols",
                        title="Temperature vs Humidity",
                    ),
                    use_container_width=True,
                )
            else:
                st.info("Daily forecast data unavailable for analysis charts.")

        with tab3:
            if not comparison_city:
                st.warning("Enter a comparison city in the sidebar to compare metrics.")
            else:
                comp_lat, comp_lon = get_coordinates(comparison_city, API_KEY)
                if comp_lat is None or comp_lon is None:
                    st.error("Unable to resolve coordinates for the comparison city.")
                else:
                    comp_weather = fetch_current_weather(comparison_city, API_KEY)
                    comp_main = comp_weather.get("main") or {}
                    comp_wind = comp_weather.get("wind") or {}
                    comp_temp = float(comp_main.get("temp", 0.0))
                    comp_humidity = float(comp_main.get("humidity", 0.0))
                    comp_wind_speed = float(comp_wind.get("speed", 0.0))

                    comp_df = pd.DataFrame(
                        {
                            "City": [city, comparison_city],
                            "Temperature (C)": [temp_c, comp_temp],
                            "Humidity (%)": [float(humidity), comp_humidity],
                            "Wind Speed (m/s)": [float(wind_speed), comp_wind_speed],
                        }
                    )
                    st.plotly_chart(
                        px.bar(
                            comp_df,
                            x="City",
                            y=["Temperature (C)", "Humidity (%)", "Wind Speed (m/s)"],
                            barmode="group",
                            title="City Weather Comparison",
                        ),
                        use_container_width=True,
                    )

                    categories = ["Temperature (C)", "Humidity (%)", "Wind Speed (m/s)"]
                    radar_fig = go.Figure()
                    for idx, row in comp_df.iterrows():
                        radar_fig.add_trace(
                            go.Scatterpolar(
                                r=[row[c] for c in categories],
                                theta=categories,
                                fill="toself",
                                name=row["City"],
                            )
                        )
                    radar_fig.update_layout(title="Weather Comparison Radar Chart")
                    st.plotly_chart(radar_fig, use_container_width=True)

    except requests.exceptions.RequestException as exc:
        st.error(f"Network or API error: {exc}")