-- ============================================
-- NYC TAXI DEMAND FORECASTING — DB SCHEMA
-- ============================================

-- 1. TAXI ZONES reference table
--    Stores the 263 NYC zone names + borough
CREATE TABLE IF NOT EXISTS taxi_zones (
    location_id     INTEGER PRIMARY KEY,
    zone_name       VARCHAR(100),
    borough         VARCHAR(50),
    service_zone    VARCHAR(50)
);

-- 2. RAW TRIPS table
--    Stores ingested trip records before cleaning
--    We don't store everything — only what we need
CREATE TABLE IF NOT EXISTS trips_raw (
    id                  BIGSERIAL PRIMARY KEY,
    pickup_datetime     TIMESTAMP NOT NULL,
    dropoff_datetime    TIMESTAMP,
    pickup_location_id  INTEGER REFERENCES taxi_zones(location_id),
    dropoff_location_id INTEGER REFERENCES taxi_zones(location_id),
    trip_distance       FLOAT,
    fare_amount         FLOAT,
    passenger_count     INTEGER,
    source_file         VARCHAR(100),   -- which parquet file this came from
    ingested_at         TIMESTAMP DEFAULT NOW()
);

-- Index for fast time-based queries
CREATE INDEX IF NOT EXISTS idx_trips_pickup_dt 
    ON trips_raw(pickup_datetime);

CREATE INDEX IF NOT EXISTS idx_trips_pickup_location 
    ON trips_raw(pickup_location_id, pickup_datetime);

-- 3. ZONE HOUR DEMAND table
--    PySpark output — aggregated demand per zone per hour
--    This is what the ML model trains on
CREATE TABLE IF NOT EXISTS zone_hour_demand (
    id              BIGSERIAL PRIMARY KEY,
    pickup_date     DATE NOT NULL,
    pickup_hour     SMALLINT NOT NULL CHECK (pickup_hour BETWEEN 0 AND 23),
    location_id     INTEGER REFERENCES taxi_zones(location_id),
    demand          INTEGER NOT NULL,       -- trip count for this zone+hour
    -- engineered features (filled by PySpark)
    day_of_week     SMALLINT,               -- 0=Monday, 6=Sunday
    is_weekend      BOOLEAN,
    is_holiday      BOOLEAN DEFAULT FALSE,
    month           SMALLINT,
    -- weather features (joined by PySpark)
    temperature_c   FLOAT,
    precipitation   FLOAT,
    wind_speed      FLOAT,
    -- lag features (computed by PySpark)
    lag_1h          FLOAT,                  -- demand 1 hour prior
    lag_24h         FLOAT,                  -- demand same hour yesterday
    lag_168h        FLOAT,                  -- demand same hour last week
    rolling_7d_avg  FLOAT,                  -- 7-day rolling average
    created_at      TIMESTAMP DEFAULT NOW(),
    UNIQUE(pickup_date, pickup_hour, location_id)
);

CREATE INDEX IF NOT EXISTS idx_zhd_date_hour 
    ON zone_hour_demand(pickup_date, pickup_hour);

CREATE INDEX IF NOT EXISTS idx_zhd_location 
    ON zone_hour_demand(location_id);

-- 4. WEATHER HOURLY table
--    Hourly weather for NYC (fetched from Open-Meteo API)
CREATE TABLE IF NOT EXISTS weather_hourly (
    id              BIGSERIAL PRIMARY KEY,
    weather_datetime TIMESTAMP UNIQUE NOT NULL,
    temperature_c   FLOAT,
    precipitation   FLOAT,      -- mm
    wind_speed      FLOAT,      -- km/h
    weather_code    INTEGER,    -- WMO weather code
    fetched_at      TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_weather_dt 
    ON weather_hourly(weather_datetime);

-- 5. PREDICTIONS LOG table
--    Every prediction the Flask app makes gets stored here
--    Power BI uses this to show predicted vs actual over time
CREATE TABLE IF NOT EXISTS predictions_log (
    id              BIGSERIAL PRIMARY KEY,
    predicted_at    TIMESTAMP DEFAULT NOW(),
    location_id     INTEGER REFERENCES taxi_zones(location_id),
    target_date     DATE NOT NULL,
    target_hour     SMALLINT NOT NULL,
    predicted_demand FLOAT NOT NULL,
    lower_bound     FLOAT,          -- confidence interval low
    upper_bound     FLOAT,          -- confidence interval high
    actual_demand   INTEGER,        -- filled in later when real data arrives
    model_version   VARCHAR(20) DEFAULT 'v1.0',
    -- SHAP explanation (top 3 features stored as JSON string)
    shap_explanation TEXT
);

CREATE INDEX IF NOT EXISTS idx_pred_location_date 
    ON predictions_log(location_id, target_date);

-- ============================================
-- VIEWS (for Power BI and Flask queries)
-- ============================================

-- Daily demand summary per borough
CREATE OR REPLACE VIEW daily_borough_demand AS
SELECT 
    zhd.pickup_date,
    tz.borough,
    SUM(zhd.demand) AS total_demand,
    AVG(zhd.demand) AS avg_hourly_demand,
    MAX(zhd.demand) AS peak_hour_demand
FROM zone_hour_demand zhd
JOIN taxi_zones tz ON zhd.location_id = tz.location_id
GROUP BY zhd.pickup_date, tz.borough;

-- Prediction accuracy view (once actuals come in)
CREATE OR REPLACE VIEW prediction_accuracy AS
SELECT 
    p.location_id,
    tz.zone_name,
    tz.borough,
    p.target_date,
    p.target_hour,
    p.predicted_demand,
    p.actual_demand,
    ABS(p.predicted_demand - p.actual_demand) AS abs_error,
    CASE 
        WHEN p.actual_demand > 0 
        THEN ABS(p.predicted_demand - p.actual_demand) / p.actual_demand * 100 
        ELSE NULL 
    END AS pct_error
FROM predictions_log p
JOIN taxi_zones tz ON p.location_id = tz.location_id
WHERE p.actual_demand IS NOT NULL;

