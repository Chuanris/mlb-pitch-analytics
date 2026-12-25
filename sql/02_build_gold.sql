CREATE OR REPLACE TABLE gold.pitcher_pitch_type_summary AS
SELECT
    pitcher_id,
    pitcher_name,
    pitcher_team,
    pitcher_throws,
    batter_stand,
    pitch_type,
    pitch_name,
    pitch_family,
    COUNT(*) AS pitch_count,
    SUM(swing_flag) AS swing_count,
    SUM(whiff_flag) AS whiff_count,
    SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) AS out_of_zone_pitch_count,
    SUM(chase_flag) AS chase_count,
    SUM(batted_ball_flag) AS batted_ball_count,
    COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL) AS measured_batted_ball_count,
    SUM(hard_hit_flag) AS hard_hit_count,
    AVG(release_speed) AS avg_velocity,
    AVG(release_spin_rate) AS avg_spin_rate,
    AVG(horizontal_movement) AS avg_horizontal_movement,
    AVG(vertical_movement) AS avg_vertical_movement,
    SUM(in_zone_flag)::DOUBLE / COUNT(*) AS zone_rate,
    SUM(swing_flag)::DOUBLE / COUNT(*) AS swing_rate,
    SUM(whiff_flag)::DOUBLE / NULLIF(SUM(swing_flag), 0) AS whiff_rate,
    SUM(chase_flag)::DOUBLE
        / NULLIF(SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END), 0) AS chase_rate,
    AVG(CASE WHEN batted_ball_flag = 1 THEN launch_speed END) AS avg_exit_velocity,
    SUM(hard_hit_flag)::DOUBLE / NULLIF(COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL), 0) AS hard_hit_rate,
    AVG(CASE WHEN batted_ball_flag = 1 THEN estimated_woba END) AS avg_estimated_woba
FROM silver.fact_pitch
GROUP BY
    pitcher_id,
    pitcher_name,
    pitcher_team,
    pitcher_throws,
    batter_stand,
    pitch_type,
    pitch_name,
    pitch_family;

CREATE OR REPLACE TABLE gold.count_strategy_summary AS
SELECT
    pitcher_id,
    pitcher_name,
    pitcher_team,
    batter_stand,
    count_state,
    pitch_type,
    pitch_name,
    COUNT(*) AS pitch_count,
    SUM(swing_flag) AS swing_count,
    SUM(whiff_flag) AS whiff_count,
    SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) AS out_of_zone_pitch_count,
    SUM(chase_flag) AS chase_count,
    COUNT(*)::DOUBLE
        / SUM(COUNT(*)) OVER (
            PARTITION BY pitcher_id, batter_stand, count_state
        ) AS usage_rate_within_count,
    AVG(release_speed) AS avg_velocity,
    SUM(in_zone_flag)::DOUBLE / COUNT(*) AS zone_rate,
    SUM(whiff_flag)::DOUBLE / NULLIF(SUM(swing_flag), 0) AS whiff_rate,
    SUM(chase_flag)::DOUBLE
        / NULLIF(SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END), 0) AS chase_rate
FROM silver.fact_pitch
GROUP BY
    pitcher_id,
    pitcher_name,
    pitcher_team,
    batter_stand,
    count_state,
    pitch_type,
    pitch_name;

CREATE OR REPLACE TABLE gold.pitcher_month_summary AS
SELECT
    DATE_TRUNC('month', game_date)::DATE AS month,
    pitcher_id,
    pitcher_name,
    pitcher_team,
    COUNT(*) AS pitch_count,
    SUM(swing_flag) AS swing_count,
    SUM(whiff_flag) AS whiff_count,
    SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) AS out_of_zone_pitch_count,
    SUM(chase_flag) AS chase_count,
    SUM(batted_ball_flag) AS batted_ball_count,
    COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL) AS measured_batted_ball_count,
    SUM(hard_hit_flag) AS hard_hit_count,
    AVG(release_speed) AS avg_velocity,
    SUM(in_zone_flag)::DOUBLE / COUNT(*) AS zone_rate,
    SUM(whiff_flag)::DOUBLE / NULLIF(SUM(swing_flag), 0) AS whiff_rate,
    SUM(chase_flag)::DOUBLE
        / NULLIF(SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END), 0) AS chase_rate,
    SUM(hard_hit_flag)::DOUBLE / NULLIF(COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL), 0) AS hard_hit_rate
FROM silver.fact_pitch
GROUP BY
    DATE_TRUNC('month', game_date)::DATE,
    pitcher_id,
    pitcher_name,
    pitcher_team;

CREATE OR REPLACE TABLE gold.tableau_pitch_detail AS
SELECT
    pitch_id,
    game_date,
    game_pk,
    pitcher_id,
    pitcher_name,
    pitcher_team,
    pitcher_throws,
    batter_stand,
    pitch_type,
    pitch_name,
    pitch_family,
    balls,
    strikes,
    count_state,
    result_group,
    release_speed,
    release_spin_rate,
    horizontal_movement,
    vertical_movement,
    plate_x,
    plate_z,
    zone,
    in_zone_flag,
    swing_flag,
    whiff_flag,
    chase_flag,
    batted_ball_flag,
    launch_speed,
    launch_angle,
    hard_hit_flag,
    estimated_woba
FROM silver.fact_pitch;

-- Reusable post-release pitch features. Only binary eligibility/label flags are
-- retained here; result text, launch metrics, estimated wOBA, and other
-- same-pitch outcomes remain outside the model feature layer.
CREATE OR REPLACE TABLE gold.pitch_model_features AS
WITH sequenced AS (
    SELECT
        pitch_id,
        game_pk,
        game_date,
        season,
        at_bat_number,
        pitch_number,
        pitcher_id,
        batter_id,
        pitcher_team,
        batter_team,
        pitcher_throws,
        batter_stand,
        same_hand_flag,
        pitch_type,
        pitch_family,
        balls,
        strikes,
        count_state,
        inning,
        inning_half,
        outs_when_up,
        runner_on_first_flag,
        runner_on_second_flag,
        runner_on_third_flag,
        batter_score_diff,
        times_through_order,
        pitcher_days_rest,
        batter_days_rest,
        pitcher_age,
        batter_age,
        tracking_regime,
        context.game_datetime_utc,
        context.game_datetime_local,
        context.local_start_hour,
        context.local_start_hour_sin,
        context.local_start_hour_cos,
        context.local_day_of_week,
        context.local_month,
        context.weekend_flag,
        context.day_night,
        context.venue_id,
        context.venue_name,
        context.time_zone_id,
        context.latitude AS venue_latitude,
        context.longitude AS venue_longitude,
        context.elevation_ft,
        context.roof_type,
        context.turf_type,
        context.temperature_f,
        context.weather_condition,
        context.wind_speed_mph,
        context.wind_direction,
        context.wind_out_flag,
        context.wind_in_flag,
        context.crosswind_flag,
        context.indoor_flag,
        release_speed,
        effective_speed,
        release_spin_rate,
        spin_axis,
        release_pos_x,
        release_pos_y,
        release_pos_z,
        release_extension,
        arm_angle,
        horizontal_movement,
        vertical_movement,
        pfx_x_arm_side,
        plate_x,
        plate_z,
        plate_x_batter_rel,
        strike_zone_top,
        strike_zone_bottom,
        normalized_plate_z,
        dist_from_zone_edge,
        in_zone_flag,
        swing_flag,
        whiff_flag,
        batted_ball_flag,
        hard_hit_flag,
        ROW_NUMBER() OVER (
            PARTITION BY game_pk, pitcher_id
            ORDER BY at_bat_number, pitch_number
        ) AS pitcher_pitch_number_in_game,
        LAG(pitch_number) OVER plate_appearance_sequence AS previous_pitch_number,
        LAG(pitch_type) OVER plate_appearance_sequence AS previous_pitch_type,
        LAG(pitch_family) OVER plate_appearance_sequence AS previous_pitch_family,
        LAG(release_speed) OVER plate_appearance_sequence AS previous_release_speed,
        LAG(plate_x) OVER plate_appearance_sequence AS previous_plate_x,
        LAG(plate_z) OVER plate_appearance_sequence AS previous_plate_z,
        release_speed - LAG(release_speed) OVER plate_appearance_sequence
            AS release_speed_change,
        plate_x - LAG(plate_x) OVER plate_appearance_sequence AS plate_x_change,
        plate_z - LAG(plate_z) OVER plate_appearance_sequence AS plate_z_change,
        SQRT(
            POW(release_pos_x - LAG(release_pos_x) OVER plate_appearance_sequence, 2)
            + POW(release_pos_z - LAG(release_pos_z) OVER plate_appearance_sequence, 2)
        ) AS tunnel_release_delta
    FROM silver.fact_pitch AS pitch
    LEFT JOIN silver.fact_game_context AS context USING (game_pk)
    WINDOW plate_appearance_sequence AS (
        PARTITION BY game_pk, at_bat_number
        ORDER BY pitch_number
    )
),
-- Pregame pitcher fastball baseline computed strictly from prior games before
-- the current game (FF -> SI -> FC fallback priority) and joined at
-- (game_pk, pitcher_id) grain so same-game fastballs can never leak.
pitcher_game_fastball_stats AS (
    SELECT
        pitcher_id,
        game_pk,
        MIN(COALESCE(game_datetime_utc, CAST(game_date AS TIMESTAMPTZ))) AS effective_game_ts,
        COUNT(*) FILTER (WHERE pitch_type = 'FF' AND release_speed IS NOT NULL) AS ff_velo_n,
        SUM(release_speed) FILTER (WHERE pitch_type = 'FF' AND release_speed IS NOT NULL) AS ff_velo_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'FF' AND vertical_movement IS NOT NULL) AS ff_ivb_n,
        SUM(vertical_movement) FILTER (WHERE pitch_type = 'FF' AND vertical_movement IS NOT NULL) AS ff_ivb_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'FF' AND pfx_x_arm_side IS NOT NULL) AS ff_hb_n,
        SUM(pfx_x_arm_side) FILTER (WHERE pitch_type = 'FF' AND pfx_x_arm_side IS NOT NULL) AS ff_hb_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'SI' AND release_speed IS NOT NULL) AS si_velo_n,
        SUM(release_speed) FILTER (WHERE pitch_type = 'SI' AND release_speed IS NOT NULL) AS si_velo_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'SI' AND vertical_movement IS NOT NULL) AS si_ivb_n,
        SUM(vertical_movement) FILTER (WHERE pitch_type = 'SI' AND vertical_movement IS NOT NULL) AS si_ivb_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'SI' AND pfx_x_arm_side IS NOT NULL) AS si_hb_n,
        SUM(pfx_x_arm_side) FILTER (WHERE pitch_type = 'SI' AND pfx_x_arm_side IS NOT NULL) AS si_hb_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'FC' AND release_speed IS NOT NULL) AS fc_velo_n,
        SUM(release_speed) FILTER (WHERE pitch_type = 'FC' AND release_speed IS NOT NULL) AS fc_velo_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'FC' AND vertical_movement IS NOT NULL) AS fc_ivb_n,
        SUM(vertical_movement) FILTER (WHERE pitch_type = 'FC' AND vertical_movement IS NOT NULL) AS fc_ivb_sum,
        COUNT(*) FILTER (WHERE pitch_type = 'FC' AND pfx_x_arm_side IS NOT NULL) AS fc_hb_n,
        SUM(pfx_x_arm_side) FILTER (WHERE pitch_type = 'FC' AND pfx_x_arm_side IS NOT NULL) AS fc_hb_sum
    FROM sequenced
    GROUP BY pitcher_id, game_pk
),
pitcher_pregame_fastball_cumulative AS (
    SELECT
        pitcher_id,
        game_pk,
        COALESCE(SUM(ff_velo_n) OVER prior_games, 0) AS prior_ff_velo_n,
        SUM(ff_velo_sum) OVER prior_games AS prior_ff_velo_sum,
        COALESCE(SUM(ff_ivb_n) OVER prior_games, 0) AS prior_ff_ivb_n,
        SUM(ff_ivb_sum) OVER prior_games AS prior_ff_ivb_sum,
        COALESCE(SUM(ff_hb_n) OVER prior_games, 0) AS prior_ff_hb_n,
        SUM(ff_hb_sum) OVER prior_games AS prior_ff_hb_sum,
        COALESCE(SUM(si_velo_n) OVER prior_games, 0) AS prior_si_velo_n,
        SUM(si_velo_sum) OVER prior_games AS prior_si_velo_sum,
        COALESCE(SUM(si_ivb_n) OVER prior_games, 0) AS prior_si_ivb_n,
        SUM(si_ivb_sum) OVER prior_games AS prior_si_ivb_sum,
        COALESCE(SUM(si_hb_n) OVER prior_games, 0) AS prior_si_hb_n,
        SUM(si_hb_sum) OVER prior_games AS prior_si_hb_sum,
        COALESCE(SUM(fc_velo_n) OVER prior_games, 0) AS prior_fc_velo_n,
        SUM(fc_velo_sum) OVER prior_games AS prior_fc_velo_sum,
        COALESCE(SUM(fc_ivb_n) OVER prior_games, 0) AS prior_fc_ivb_n,
        SUM(fc_ivb_sum) OVER prior_games AS prior_fc_ivb_sum,
        COALESCE(SUM(fc_hb_n) OVER prior_games, 0) AS prior_fc_hb_n,
        SUM(fc_hb_sum) OVER prior_games AS prior_fc_hb_sum
    FROM pitcher_game_fastball_stats
    WINDOW prior_games AS (
        PARTITION BY pitcher_id
        ORDER BY effective_game_ts, game_pk
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
),
pitcher_pregame_fastball_baseline AS (
    SELECT
        pitcher_id,
        game_pk,
        CASE
            WHEN prior_ff_velo_n > 0 THEN prior_ff_velo_sum::DOUBLE / prior_ff_velo_n
            WHEN prior_si_velo_n > 0 THEN prior_si_velo_sum::DOUBLE / prior_si_velo_n
            WHEN prior_fc_velo_n > 0 THEN prior_fc_velo_sum::DOUBLE / prior_fc_velo_n
            ELSE NULL
        END AS pregame_fb_velo,
        CASE
            WHEN prior_ff_velo_n > 0 THEN prior_ff_ivb_sum::DOUBLE / NULLIF(prior_ff_ivb_n, 0)
            WHEN prior_si_velo_n > 0 THEN prior_si_ivb_sum::DOUBLE / NULLIF(prior_si_ivb_n, 0)
            WHEN prior_fc_velo_n > 0 THEN prior_fc_ivb_sum::DOUBLE / NULLIF(prior_fc_ivb_n, 0)
            ELSE NULL
        END AS pregame_fb_ivb,
        CASE
            WHEN prior_ff_velo_n > 0 THEN prior_ff_hb_sum::DOUBLE / NULLIF(prior_ff_hb_n, 0)
            WHEN prior_si_velo_n > 0 THEN prior_si_hb_sum::DOUBLE / NULLIF(prior_si_hb_n, 0)
            WHEN prior_fc_velo_n > 0 THEN prior_fc_hb_sum::DOUBLE / NULLIF(prior_fc_hb_n, 0)
            ELSE NULL
        END AS pregame_fb_hb
    FROM pitcher_pregame_fastball_cumulative
)
SELECT
    sequenced.*,
    sequenced.release_speed - baseline.pregame_fb_velo AS velo_diff_vs_ff,
    sequenced.vertical_movement - baseline.pregame_fb_ivb AS ivb_diff_vs_ff,
    sequenced.pfx_x_arm_side - baseline.pregame_fb_hb AS hb_diff_vs_ff
FROM sequenced
LEFT JOIN pitcher_pregame_fastball_baseline AS baseline USING (game_pk, pitcher_id);

-- Pregame rolling form is calculated only from eligible events that occurred
-- before the current game's first eligible event. The snapshot is then shared
-- by every eligible pitch in that player-game, so the current game can never
-- leak into its own features.
CREATE OR REPLACE TABLE gold.training_pitch_whiff AS
WITH eligible AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS pitcher_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS batter_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, pitch_type, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS pitcher_pitch_type_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, pitch_type, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS batter_pitch_type_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, batter_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS matchup_game_event_number
    FROM gold.pitch_model_features
    WHERE swing_flag = 1
),
history AS (
    SELECT
        *,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING
        ) AS pitcher_swings_prior_200,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING
        ) AS pitcher_whiff_rate_prior_200_swings,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_swings_prior_30d,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_whiff_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_swings_prior_14d,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_whiff_rate_prior_14d,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING
        ) AS batter_swings_prior_50,
        AVG(whiff_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING
        ) AS batter_whiff_rate_prior_50_swings,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_swings_prior_30d,
        AVG(whiff_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_whiff_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_swings_prior_14d,
        AVG(whiff_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_whiff_rate_prior_14d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING
        ) AS pitcher_pitch_type_swings_prior_100,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING
        ) AS pitcher_pitch_type_whiff_rate_prior_100_swings,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_pitch_type_swings_prior_30d,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_pitch_type_whiff_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS batter_pitch_type_swings_prior_30,
        AVG(whiff_flag) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS batter_pitch_type_whiff_rate_prior_30_swings,
        COUNT(*) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_pitch_type_swings_prior_30d,
        AVG(whiff_flag) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_pitch_type_whiff_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS matchup_swings_prior_30,
        AVG(whiff_flag) OVER (
            PARTITION BY pitcher_id, batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS matchup_whiff_rate_prior_30_swings
    FROM eligible
),
pitcher_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        pitcher_swings_prior_200,
        pitcher_whiff_rate_prior_200_swings,
        pitcher_swings_prior_30d,
        pitcher_whiff_rate_prior_30d,
        pitcher_swings_prior_14d,
        pitcher_whiff_rate_prior_14d
    FROM history
    WHERE pitcher_game_event_number = 1
),
batter_game_history AS (
    SELECT
        game_pk,
        batter_id,
        batter_swings_prior_50,
        batter_whiff_rate_prior_50_swings,
        batter_swings_prior_30d,
        batter_whiff_rate_prior_30d,
        batter_swings_prior_14d,
        batter_whiff_rate_prior_14d
    FROM history
    WHERE batter_game_event_number = 1
),
pitcher_pitch_type_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        pitch_type,
        pitcher_pitch_type_swings_prior_100,
        pitcher_pitch_type_whiff_rate_prior_100_swings,
        pitcher_pitch_type_swings_prior_30d,
        pitcher_pitch_type_whiff_rate_prior_30d
    FROM history
    WHERE pitcher_pitch_type_game_event_number = 1
),
batter_pitch_type_game_history AS (
    SELECT
        game_pk,
        batter_id,
        pitch_type,
        batter_pitch_type_swings_prior_30,
        batter_pitch_type_whiff_rate_prior_30_swings,
        batter_pitch_type_swings_prior_30d,
        batter_pitch_type_whiff_rate_prior_30d
    FROM history
    WHERE batter_pitch_type_game_event_number = 1
),
matchup_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        batter_id,
        matchup_swings_prior_30,
        matchup_whiff_rate_prior_30_swings
    FROM history
    WHERE matchup_game_event_number = 1
)
SELECT
    eligible.* EXCLUDE (
        swing_flag, whiff_flag, batted_ball_flag, hard_hit_flag,
        pitcher_game_event_number, batter_game_event_number,
        pitcher_pitch_type_game_event_number,
        batter_pitch_type_game_event_number,
        matchup_game_event_number
    ),
    pitcher_history.pitcher_swings_prior_200,
    pitcher_history.pitcher_whiff_rate_prior_200_swings,
    pitcher_history.pitcher_swings_prior_30d,
    pitcher_history.pitcher_whiff_rate_prior_30d,
    pitcher_history.pitcher_swings_prior_14d,
    pitcher_history.pitcher_whiff_rate_prior_14d,
    batter_history.batter_swings_prior_50,
    batter_history.batter_whiff_rate_prior_50_swings,
    batter_history.batter_swings_prior_30d,
    batter_history.batter_whiff_rate_prior_30d,
    batter_history.batter_swings_prior_14d,
    batter_history.batter_whiff_rate_prior_14d,
    pitcher_pitch_type_history.pitcher_pitch_type_swings_prior_100,
    pitcher_pitch_type_history.pitcher_pitch_type_whiff_rate_prior_100_swings,
    pitcher_pitch_type_history.pitcher_pitch_type_swings_prior_30d,
    pitcher_pitch_type_history.pitcher_pitch_type_whiff_rate_prior_30d,
    batter_pitch_type_history.batter_pitch_type_swings_prior_30,
    batter_pitch_type_history.batter_pitch_type_whiff_rate_prior_30_swings,
    batter_pitch_type_history.batter_pitch_type_swings_prior_30d,
    batter_pitch_type_history.batter_pitch_type_whiff_rate_prior_30d,
    matchup_history.matchup_swings_prior_30,
    matchup_history.matchup_whiff_rate_prior_30_swings,
    eligible.whiff_flag AS target_whiff
FROM eligible
JOIN pitcher_game_history AS pitcher_history USING (game_pk, pitcher_id)
JOIN batter_game_history AS batter_history USING (game_pk, batter_id)
JOIN pitcher_pitch_type_game_history AS pitcher_pitch_type_history USING (game_pk, pitcher_id, pitch_type)
JOIN batter_pitch_type_game_history AS batter_pitch_type_history USING (game_pk, batter_id, pitch_type)
JOIN matchup_game_history AS matchup_history USING (game_pk, pitcher_id, batter_id);

CREATE OR REPLACE TABLE gold.training_pitch_hard_hit AS
WITH eligible AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS pitcher_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS batter_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, pitch_type, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS pitcher_pitch_type_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, pitch_type, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS batter_pitch_type_game_event_number,
        ROW_NUMBER() OVER (
            PARTITION BY pitcher_id, batter_id, game_pk
            ORDER BY at_bat_number, pitch_number, pitch_id
        ) AS matchup_game_event_number
    FROM gold.pitch_model_features
    WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL
),
history AS (
    SELECT
        *,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING
        ) AS pitcher_batted_balls_prior_200,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 200 PRECEDING AND 1 PRECEDING
        ) AS pitcher_hard_hit_rate_allowed_prior_200_batted_balls,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_batted_balls_prior_30d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_hard_hit_rate_allowed_prior_30d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_batted_balls_prior_14d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_hard_hit_rate_allowed_prior_14d,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING
        ) AS batter_batted_balls_prior_50,
        AVG(hard_hit_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING
        ) AS batter_hard_hit_rate_prior_50_batted_balls,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_batted_balls_prior_30d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_hard_hit_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_batted_balls_prior_14d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY batter_id
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '14 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_hard_hit_rate_prior_14d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING
        ) AS pitcher_pitch_type_batted_balls_prior_100,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING
        ) AS pitcher_pitch_type_hard_hit_rate_allowed_prior_100_batted_balls,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_pitch_type_batted_balls_prior_30d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS pitcher_pitch_type_hard_hit_rate_allowed_prior_30d,
        COUNT(*) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS batter_pitch_type_batted_balls_prior_30,
        AVG(hard_hit_flag) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS batter_pitch_type_hard_hit_rate_prior_30_batted_balls,
        COUNT(*) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_pitch_type_batted_balls_prior_30d,
        AVG(hard_hit_flag) OVER (
            PARTITION BY batter_id, pitch_type
            ORDER BY game_datetime_utc
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 microsecond' PRECEDING
        ) AS batter_pitch_type_hard_hit_rate_prior_30d,
        COUNT(*) OVER (
            PARTITION BY pitcher_id, batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS matchup_batted_balls_prior_20,
        AVG(hard_hit_flag) OVER (
            PARTITION BY pitcher_id, batter_id
            ORDER BY game_datetime_utc, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS matchup_hard_hit_rate_prior_20_batted_balls
    FROM eligible
),
pitcher_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        pitcher_batted_balls_prior_200,
        pitcher_hard_hit_rate_allowed_prior_200_batted_balls,
        pitcher_batted_balls_prior_30d,
        pitcher_hard_hit_rate_allowed_prior_30d,
        pitcher_batted_balls_prior_14d,
        pitcher_hard_hit_rate_allowed_prior_14d
    FROM history
    WHERE pitcher_game_event_number = 1
),
batter_game_history AS (
    SELECT
        game_pk,
        batter_id,
        batter_batted_balls_prior_50,
        batter_hard_hit_rate_prior_50_batted_balls,
        batter_batted_balls_prior_30d,
        batter_hard_hit_rate_prior_30d,
        batter_batted_balls_prior_14d,
        batter_hard_hit_rate_prior_14d
    FROM history
    WHERE batter_game_event_number = 1
),
pitcher_pitch_type_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        pitch_type,
        pitcher_pitch_type_batted_balls_prior_100,
        pitcher_pitch_type_hard_hit_rate_allowed_prior_100_batted_balls,
        pitcher_pitch_type_batted_balls_prior_30d,
        pitcher_pitch_type_hard_hit_rate_allowed_prior_30d
    FROM history
    WHERE pitcher_pitch_type_game_event_number = 1
),
batter_pitch_type_game_history AS (
    SELECT
        game_pk,
        batter_id,
        pitch_type,
        batter_pitch_type_batted_balls_prior_30,
        batter_pitch_type_hard_hit_rate_prior_30_batted_balls,
        batter_pitch_type_batted_balls_prior_30d,
        batter_pitch_type_hard_hit_rate_prior_30d
    FROM history
    WHERE batter_pitch_type_game_event_number = 1
),
matchup_game_history AS (
    SELECT
        game_pk,
        pitcher_id,
        batter_id,
        matchup_batted_balls_prior_20,
        matchup_hard_hit_rate_prior_20_batted_balls
    FROM history
    WHERE matchup_game_event_number = 1
)
SELECT
    eligible.* EXCLUDE (
        swing_flag, whiff_flag, batted_ball_flag, hard_hit_flag,
        pitcher_game_event_number, batter_game_event_number,
        pitcher_pitch_type_game_event_number,
        batter_pitch_type_game_event_number,
        matchup_game_event_number
    ),
    pitcher_history.pitcher_batted_balls_prior_200,
    pitcher_history.pitcher_hard_hit_rate_allowed_prior_200_batted_balls,
    pitcher_history.pitcher_batted_balls_prior_30d,
    pitcher_history.pitcher_hard_hit_rate_allowed_prior_30d,
    pitcher_history.pitcher_batted_balls_prior_14d,
    pitcher_history.pitcher_hard_hit_rate_allowed_prior_14d,
    batter_history.batter_batted_balls_prior_50,
    batter_history.batter_hard_hit_rate_prior_50_batted_balls,
    batter_history.batter_batted_balls_prior_30d,
    batter_history.batter_hard_hit_rate_prior_30d,
    batter_history.batter_batted_balls_prior_14d,
    batter_history.batter_hard_hit_rate_prior_14d,
    pitcher_pitch_type_history.pitcher_pitch_type_batted_balls_prior_100,
    pitcher_pitch_type_history.pitcher_pitch_type_hard_hit_rate_allowed_prior_100_batted_balls,
    pitcher_pitch_type_history.pitcher_pitch_type_batted_balls_prior_30d,
    pitcher_pitch_type_history.pitcher_pitch_type_hard_hit_rate_allowed_prior_30d,
    batter_pitch_type_history.batter_pitch_type_batted_balls_prior_30,
    batter_pitch_type_history.batter_pitch_type_hard_hit_rate_prior_30_batted_balls,
    batter_pitch_type_history.batter_pitch_type_batted_balls_prior_30d,
    batter_pitch_type_history.batter_pitch_type_hard_hit_rate_prior_30d,
    matchup_history.matchup_batted_balls_prior_20,
    matchup_history.matchup_hard_hit_rate_prior_20_batted_balls,
    eligible.hard_hit_flag AS target_hard_hit
FROM eligible
JOIN pitcher_game_history AS pitcher_history USING (game_pk, pitcher_id)
JOIN batter_game_history AS batter_history USING (game_pk, batter_id)
JOIN pitcher_pitch_type_game_history AS pitcher_pitch_type_history USING (game_pk, pitcher_id, pitch_type)
JOIN batter_pitch_type_game_history AS batter_pitch_type_history USING (game_pk, batter_id, pitch_type)
JOIN matchup_game_history AS matchup_history USING (game_pk, pitcher_id, batter_id);

-- Pitch-level expected run value training mart for Stuff+ / Location+ / Pitching+.
-- Joins delta_run_exp strictly as target_run_exp while keeping same-pitch outcome
-- columns (pitch_description, plate_appearance_event, launch_speed, launch_angle,
-- estimated_woba, and outcome flags) excluded from the feature set.
CREATE OR REPLACE TABLE gold.training_pitch_run_value AS
SELECT
    features.* EXCLUDE (
        swing_flag, whiff_flag, batted_ball_flag, hard_hit_flag
    ),
    fact.delta_run_exp AS target_run_exp
FROM gold.pitch_model_features AS features
JOIN silver.fact_pitch AS fact USING (pitch_id)
WHERE fact.delta_run_exp IS NOT NULL;

-- Pitch-level hitter Process+ training mart (Decision+ / Contact+ / Power+).
-- Grain is 1 row per pitch from silver.fact_pitch joined with game context and
-- strictly pregame-frozen batter rolling history (computed exclusively from games
-- prior to (batter_id, game_pk) so current-game swings, chases, and batted balls
-- can never leak into pregame features).
CREATE OR REPLACE TABLE gold.training_hitter_process AS
WITH base AS (
    SELECT
        pitch.pitch_id,
        pitch.game_pk,
        pitch.game_date,
        pitch.season,
        pitch.at_bat_number,
        pitch.pitch_number,
        pitch.pitcher_id,
        pitch.batter_id,
        pitch.pitcher_team,
        pitch.batter_team,
        context.game_datetime_utc,
        COALESCE(context.game_datetime_utc, CAST(pitch.game_date AS TIMESTAMPTZ)) AS effective_game_ts,
        context.temperature_f,
        context.wind_speed_mph,
        context.elevation_ft,
        context.roof_type,
        pitch.pitch_type,
        pitch.pitch_family,
        pitch.release_speed,
        pitch.horizontal_movement,
        pitch.vertical_movement,
        pitch.pfx_x_arm_side,
        pitch.release_extension,
        pitch.arm_angle,
        pitch.plate_x,
        pitch.plate_z,
        pitch.plate_x_batter_rel,
        pitch.normalized_plate_z,
        pitch.dist_from_zone_edge,
        pitch.balls,
        pitch.strikes,
        pitch.count_state,
        pitch.batter_stand,
        pitch.pitcher_throws,
        pitch.same_hand_flag,
        pitch.batter_age,
        pitch.times_through_order,
        pitch.in_zone_flag,
        pitch.plate_appearance_event,
        pitch.swing_flag,
        pitch.whiff_flag,
        pitch.chase_flag,
        pitch.batted_ball_flag,
        pitch.hard_hit_flag,
        pitch.bat_speed,
        pitch.swing_length,
        pitch.attack_angle,
        pitch.attack_direction,
        pitch.swing_path_tilt,
        pitch.fast_swing_flag,
        pitch.spray_angle_deg,
        pitch.spray_angle_batter_rel,
        pitch.pull_air_flag,
        pitch.squared_up_flag,
        pitch.blast_flag,
        pitch.launch_speed,
        pitch.launch_angle,
        pitch.estimated_woba,
        pitch.woba_value,
        pitch.woba_denom,
        pitch.home_run_flag,
        pitch.delta_run_exp
    FROM silver.fact_pitch AS pitch
    LEFT JOIN silver.fact_game_context AS context USING (game_pk)
),
batter_games AS (
    SELECT
        batter_id,
        game_pk,
        MIN(effective_game_ts) AS effective_game_ts
    FROM base
    GROUP BY batter_id, game_pk
),
swing_events AS (
    SELECT
        batter_id,
        game_pk,
        effective_game_ts,
        at_bat_number,
        pitch_number,
        pitch_id,
        bat_speed,
        swing_length,
        attack_angle,
        fast_swing_flag,
        1 - whiff_flag AS contact_flag,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, game_pk
            ORDER BY at_bat_number DESC, pitch_number DESC, pitch_id DESC
        ) AS rev_game_event_number
    FROM base
    WHERE swing_flag = 1
),
swing_end_of_game AS (
    SELECT
        batter_id,
        game_pk,
        COUNT(*) OVER prior_100_swings AS eog_swings_100,
        AVG(bat_speed) OVER prior_100_swings AS eog_bat_speed_100,
        AVG(swing_length) OVER prior_100_swings AS eog_swing_length_100,
        AVG(attack_angle) OVER prior_100_swings AS eog_attack_angle_100,
        AVG(fast_swing_flag) OVER prior_100_swings AS eog_fast_swing_rate_100,
        AVG(contact_flag) OVER prior_100_swings AS eog_contact_rate_100
    FROM swing_events
    WINDOW prior_100_swings AS (
        PARTITION BY batter_id
        ORDER BY effective_game_ts, game_pk, at_bat_number, pitch_number, pitch_id
        ROWS BETWEEN 99 PRECEDING AND CURRENT ROW
    )
    QUALIFY rev_game_event_number = 1
),
ooz_events AS (
    SELECT
        batter_id,
        game_pk,
        effective_game_ts,
        at_bat_number,
        pitch_number,
        pitch_id,
        chase_flag,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, game_pk
            ORDER BY at_bat_number DESC, pitch_number DESC, pitch_id DESC
        ) AS rev_game_event_number
    FROM base
    WHERE in_zone_flag = 0
),
ooz_end_of_game AS (
    SELECT
        batter_id,
        game_pk,
        AVG(chase_flag) OVER (
            PARTITION BY batter_id
            ORDER BY effective_game_ts, game_pk, at_bat_number, pitch_number, pitch_id
            ROWS BETWEEN 99 PRECEDING AND CURRENT ROW
        ) AS eog_chase_rate_100
    FROM ooz_events
    QUALIFY rev_game_event_number = 1
),
bbe_events AS (
    SELECT
        batter_id,
        game_pk,
        effective_game_ts,
        at_bat_number,
        pitch_number,
        pitch_id,
        pull_air_flag,
        squared_up_flag,
        estimated_woba,
        ROW_NUMBER() OVER (
            PARTITION BY batter_id, game_pk
            ORDER BY at_bat_number DESC, pitch_number DESC, pitch_id DESC
        ) AS rev_game_event_number
    FROM base
    WHERE batted_ball_flag = 1
),
bbe_end_of_game AS (
    SELECT
        batter_id,
        game_pk,
        COUNT(*) OVER prior_100_bbe AS eog_bbe_100,
        AVG(pull_air_flag) OVER prior_100_bbe AS eog_pull_air_rate_100,
        AVG(squared_up_flag) OVER prior_100_bbe AS eog_squared_up_rate_100,
        AVG(estimated_woba) OVER prior_100_bbe AS eog_xwoba_100
    FROM bbe_events
    WINDOW prior_100_bbe AS (
        PARTITION BY batter_id
        ORDER BY effective_game_ts, game_pk, at_bat_number, pitch_number, pitch_id
        ROWS BETWEEN 99 PRECEDING AND CURRENT ROW
    )
    QUALIFY rev_game_event_number = 1
),
batter_game_links AS (
    SELECT
        bg.batter_id,
        bg.game_pk,
        LAST_VALUE(sw.game_pk IGNORE NULLS) OVER prior_games AS prev_swing_game_pk,
        LAST_VALUE(ooz.game_pk IGNORE NULLS) OVER prior_games AS prev_ooz_game_pk,
        LAST_VALUE(bbe.game_pk IGNORE NULLS) OVER prior_games AS prev_bbe_game_pk
    FROM batter_games AS bg
    LEFT JOIN swing_end_of_game AS sw USING (batter_id, game_pk)
    LEFT JOIN ooz_end_of_game AS ooz USING (batter_id, game_pk)
    LEFT JOIN bbe_end_of_game AS bbe USING (batter_id, game_pk)
    WINDOW prior_games AS (
        PARTITION BY bg.batter_id
        ORDER BY bg.effective_game_ts, bg.game_pk
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    )
),
batter_pregame_history AS (
    SELECT
        links.batter_id,
        links.game_pk,
        COALESCE(prev_sw.eog_swings_100, 0) AS batter_swings_prior_100,
        prev_sw.eog_bat_speed_100 AS batter_bat_speed_prior_100,
        prev_sw.eog_swing_length_100 AS batter_swing_length_prior_100,
        prev_sw.eog_attack_angle_100 AS batter_attack_angle_prior_100,
        prev_sw.eog_fast_swing_rate_100 AS batter_fast_swing_rate_prior_100,
        prev_sw.eog_contact_rate_100 AS batter_contact_rate_prior_100,
        prev_ooz.eog_chase_rate_100 AS batter_chase_rate_prior_100,
        COALESCE(prev_bbe.eog_bbe_100, 0) AS batter_bbe_prior_100,
        prev_bbe.eog_pull_air_rate_100 AS batter_pull_air_rate_prior_100,
        prev_bbe.eog_squared_up_rate_100 AS batter_squared_up_rate_prior_100,
        prev_bbe.eog_xwoba_100 AS batter_xwoba_prior_100
    FROM batter_game_links AS links
    LEFT JOIN swing_end_of_game AS prev_sw
        ON prev_sw.batter_id = links.batter_id
       AND prev_sw.game_pk = links.prev_swing_game_pk
    LEFT JOIN ooz_end_of_game AS prev_ooz
        ON prev_ooz.batter_id = links.batter_id
       AND prev_ooz.game_pk = links.prev_ooz_game_pk
    LEFT JOIN bbe_end_of_game AS prev_bbe
        ON prev_bbe.batter_id = links.batter_id
       AND prev_bbe.game_pk = links.prev_bbe_game_pk
)
SELECT
    base.* EXCLUDE (effective_game_ts),
    hist.batter_swings_prior_100,
    hist.batter_bat_speed_prior_100,
    hist.batter_swing_length_prior_100,
    hist.batter_attack_angle_prior_100,
    hist.batter_fast_swing_rate_prior_100,
    hist.batter_contact_rate_prior_100,
    hist.batter_chase_rate_prior_100,
    hist.batter_bbe_prior_100,
    hist.batter_pull_air_rate_prior_100,
    hist.batter_squared_up_rate_prior_100,
    hist.batter_xwoba_prior_100
FROM base
JOIN batter_pregame_history AS hist USING (batter_id, game_pk);
