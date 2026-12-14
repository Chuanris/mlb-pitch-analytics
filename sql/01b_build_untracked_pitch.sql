-- Real regular-season pitches that Statcast recorded without a pitch classification.
-- silver.fact_pitch requires pitch_type because every downstream metric and model is
-- grouped by it, so these rows are quarantined here instead of being dropped. Source
-- reconciliation counts them, so official pitch totals still add up.
-- Kept in its own file: sql/01_build_silver.sql is part of the frozen model feature
-- contract (src/model_release.py), and this table does not feed any model.
CREATE OR REPLACE TABLE silver.untracked_pitch AS
SELECT
    CONCAT(
        CAST(game_pk AS VARCHAR), '-',
        CAST(at_bat_number AS VARCHAR), '-',
        CAST(pitch_number AS VARCHAR)
    ) AS pitch_id,
    CAST(game_pk AS BIGINT) AS game_pk,
    CAST(game_date AS DATE) AS game_date,
    CAST(game_year AS INTEGER) AS season,
    CAST(at_bat_number AS INTEGER) AS at_bat_number,
    CAST(pitch_number AS INTEGER) AS pitch_number,
    CAST(pitcher AS BIGINT) AS pitcher_id,
    CAST(batter AS BIGINT) AS batter_id,
    CAST(description AS VARCHAR) AS description,
    CAST(events AS VARCHAR) AS event,
    CAST(loaded_at_utc AS VARCHAR) AS loaded_at_utc
FROM bronze.raw_statcast AS raw
WHERE game_type = 'R'
  AND EXISTS (
      SELECT 1
      FROM metadata.pipeline_ranges AS configured
      WHERE CAST(raw.game_year AS INTEGER) = configured.season
        AND CAST(raw.game_date AS DATE) BETWEEN configured.start_date AND configured.end_date
  )
  AND pitch_type IS NULL
  AND description IS NOT NULL
  AND description NOT IN ('automatic_ball', 'automatic_strike')
  AND game_pk IS NOT NULL
  AND at_bat_number IS NOT NULL
  AND pitch_number IS NOT NULL
QUALIFY ROW_NUMBER() OVER (PARTITION BY pitch_id ORDER BY loaded_at_utc DESC) = 1;
