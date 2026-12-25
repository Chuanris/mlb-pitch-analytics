CREATE OR REPLACE TABLE silver.dim_pitch_type AS
SELECT *
FROM (
    VALUES
        ('FF', '4-Seam Fastball', 'Fastball'),
        ('SI', 'Sinker', 'Fastball'),
        ('FC', 'Cutter', 'Fastball'),
        ('SL', 'Slider', 'Breaking'),
        ('ST', 'Sweeper', 'Breaking'),
        ('CU', 'Curveball', 'Breaking'),
        ('KC', 'Knuckle Curve', 'Breaking'),
        ('SV', 'Slurve', 'Breaking'),
        ('CH', 'Changeup', 'Offspeed'),
        ('FS', 'Split-Finger', 'Offspeed'),
        ('FO', 'Forkball', 'Offspeed'),
        ('KN', 'Knuckleball', 'Other'),
        ('EP', 'Eephus', 'Other'),
        ('PO', 'Pitchout', 'Other')
) AS mapping(pitch_type, pitch_name_standard, pitch_family);

CREATE OR REPLACE TABLE silver.fact_pitch AS
WITH cleaned AS (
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
        CAST(inning AS INTEGER) AS inning,
        CAST(inning_topbot AS VARCHAR) AS inning_half,
        CAST(pitcher AS BIGINT) AS pitcher_id,
        CAST(player_name AS VARCHAR) AS pitcher_name,
        CASE WHEN inning_topbot = 'Top' THEN home_team ELSE away_team END AS pitcher_team,
        CAST(batter AS BIGINT) AS batter_id,
        CASE WHEN inning_topbot = 'Top' THEN away_team ELSE home_team END AS batter_team,
        CAST(stand AS VARCHAR) AS batter_stand,
        CAST(p_throws AS VARCHAR) AS pitcher_throws,
        CASE
            WHEN stand IS NULL OR p_throws IS NULL THEN NULL
            WHEN stand = p_throws THEN 1
            ELSE 0
        END AS same_hand_flag,
        CAST(pitch_type AS VARCHAR) AS pitch_type,
        COALESCE(mapping.pitch_name_standard, CAST(raw.pitch_name AS VARCHAR), CAST(pitch_type AS VARCHAR)) AS pitch_name,
        COALESCE(mapping.pitch_family, 'Other') AS pitch_family,
        CAST(balls AS INTEGER) AS balls,
        CAST(strikes AS INTEGER) AS strikes,
        CASE
            WHEN balls = 0 AND strikes = 0 THEN 'First Pitch'
            WHEN strikes = 2 THEN 'Two Strikes'
            WHEN strikes > balls THEN 'Pitcher Ahead'
            WHEN balls > strikes THEN 'Hitter Ahead'
            ELSE 'Even'
        END AS count_state,
        CAST(description AS VARCHAR) AS pitch_description,
        CAST(events AS VARCHAR) AS plate_appearance_event,
        CASE
            WHEN description IN (
                'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip',
                'hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score',
                'foul_bunt', 'missed_bunt', 'bunt_foul_tip'
            ) THEN 1 ELSE 0
        END AS swing_flag,
        CASE
            WHEN description IN ('swinging_strike', 'swinging_strike_blocked', 'missed_bunt')
            THEN 1 ELSE 0
        END AS whiff_flag,
        CASE WHEN zone BETWEEN 1 AND 9 THEN 1 ELSE 0 END AS in_zone_flag,
        CASE
            WHEN zone NOT BETWEEN 1 AND 9
             AND description IN (
                'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip',
                'hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score',
                'foul_bunt', 'missed_bunt', 'bunt_foul_tip'
             ) THEN 1 ELSE 0
        END AS chase_flag,
        CASE
            WHEN description IN ('hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score')
            THEN 1 ELSE 0
        END AS batted_ball_flag,
        CASE
            WHEN description IN ('hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score')
             AND launch_speed IS NULL THEN NULL
            WHEN description IN ('hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score')
             AND launch_speed >= 95 THEN 1 ELSE 0
        END AS hard_hit_flag,
        CASE
            WHEN description IN ('swinging_strike', 'swinging_strike_blocked', 'missed_bunt') THEN 'Whiff'
            WHEN description IN ('called_strike') THEN 'Called Strike'
            WHEN description IN ('foul', 'foul_tip', 'foul_bunt', 'bunt_foul_tip') THEN 'Foul'
            WHEN description IN ('hit_into_play', 'hit_into_play_no_out', 'hit_into_play_score') THEN 'In Play'
            WHEN description IN ('ball', 'blocked_ball', 'pitchout', 'hit_by_pitch') THEN 'Ball'
            ELSE 'Other'
        END AS result_group,
        CAST(release_speed AS DOUBLE) AS release_speed,
        CAST(effective_speed AS DOUBLE) AS effective_speed,
        CAST(release_spin_rate AS DOUBLE) AS release_spin_rate,
        CAST(spin_axis AS DOUBLE) AS spin_axis,
        CAST(release_pos_x AS DOUBLE) AS release_pos_x,
        CAST(release_pos_y AS DOUBLE) AS release_pos_y,
        CAST(release_pos_z AS DOUBLE) AS release_pos_z,
        CAST(release_extension AS DOUBLE) AS release_extension,
        CAST(arm_angle AS DOUBLE) AS arm_angle,
        CAST(pfx_x AS DOUBLE) AS horizontal_movement,
        CAST(pfx_z AS DOUBLE) AS vertical_movement,
        -- Arm-side-aligned horizontal movement: flips sign for LHP so RHP and LHP
        -- share the same arm-side (< 0) vs glove-side (> 0) movement axis.
        CASE
            WHEN p_throws = 'L' THEN -CAST(pfx_x AS DOUBLE)
            WHEN p_throws = 'R' THEN CAST(pfx_x AS DOUBLE)
            ELSE NULL
        END AS pfx_x_arm_side,
        CAST(plate_x AS DOUBLE) AS plate_x,
        CAST(plate_z AS DOUBLE) AS plate_z,
        -- Batter-relative horizontal location: flips sign for LHB so negative is
        -- inside and positive is away for both RHB and LHB.
        CASE
            WHEN stand = 'L' THEN -CAST(plate_x AS DOUBLE)
            WHEN stand = 'R' THEN CAST(plate_x AS DOUBLE)
            ELSE NULL
        END AS plate_x_batter_rel,
        CAST(sz_top AS DOUBLE) AS strike_zone_top,
        CAST(sz_bot AS DOUBLE) AS strike_zone_bottom,
        CASE
            WHEN sz_top > sz_bot THEN (plate_z - sz_bot) / (sz_top - sz_bot)
            ELSE NULL
        END::DOUBLE AS normalized_plate_z,
        -- Signed Euclidean distance (ft) from the strike-zone rectangle [-0.83, 0.83] x [sz_bot, sz_top]:
        -- negative inside the zone (distance to nearest edge), 0.0 on the boundary, positive outside.
        CASE
            WHEN plate_x IS NULL OR plate_z IS NULL OR sz_top IS NULL OR sz_bot IS NULL
                 OR CAST(sz_top AS DOUBLE) <= CAST(sz_bot AS DOUBLE) THEN NULL
            WHEN ABS(CAST(plate_x AS DOUBLE)) <= 0.83
                 AND CAST(plate_z AS DOUBLE) BETWEEN CAST(sz_bot AS DOUBLE) AND CAST(sz_top AS DOUBLE)
                THEN 0.0 - LEAST(
                    0.83 - ABS(CAST(plate_x AS DOUBLE)),
                    CAST(plate_z AS DOUBLE) - CAST(sz_bot AS DOUBLE),
                    CAST(sz_top AS DOUBLE) - CAST(plate_z AS DOUBLE)
                )
            ELSE SQRT(
                POW(GREATEST(ABS(CAST(plate_x AS DOUBLE)) - 0.83, 0.0), 2)
                + POW(
                    GREATEST(
                        CAST(sz_bot AS DOUBLE) - CAST(plate_z AS DOUBLE),
                        CAST(plate_z AS DOUBLE) - CAST(sz_top AS DOUBLE),
                        0.0
                    ),
                    2
                )
            )
        END::DOUBLE AS dist_from_zone_edge,
        CAST(zone AS INTEGER) AS zone,
        CAST(outs_when_up AS INTEGER) AS outs_when_up,
        CASE WHEN on_1b IS NOT NULL THEN 1 ELSE 0 END AS runner_on_first_flag,
        CASE WHEN on_2b IS NOT NULL THEN 1 ELSE 0 END AS runner_on_second_flag,
        CASE WHEN on_3b IS NOT NULL THEN 1 ELSE 0 END AS runner_on_third_flag,
        CAST(bat_score - fld_score AS INTEGER) AS batter_score_diff,
        CAST(n_thruorder_pitcher AS INTEGER) AS times_through_order,
        CAST(pitcher_days_since_prev_game AS DOUBLE) AS pitcher_days_rest,
        CAST(batter_days_since_prev_game AS DOUBLE) AS batter_days_rest,
        CAST(age_pit AS DOUBLE) AS pitcher_age,
        CAST(age_bat AS DOUBLE) AS batter_age,
        CASE
            WHEN game_year >= 2026 THEN '2026_ABS_ALIGNMENT'
            ELSE 'PRE_2026_TRACKING'
        END AS tracking_regime,
        CAST(launch_speed AS DOUBLE) AS launch_speed,
        CAST(launch_angle AS DOUBLE) AS launch_angle,
        CAST(estimated_woba_using_speedangle AS DOUBLE) AS estimated_woba,
        CAST(delta_run_exp AS DOUBLE) AS delta_run_exp,
        CAST(bat_speed AS DOUBLE) AS bat_speed,
        CAST(swing_length AS DOUBLE) AS swing_length,
        CAST(attack_angle AS DOUBLE) AS attack_angle,
        CAST(attack_direction AS DOUBLE) AS attack_direction,
        CAST(swing_path_tilt AS DOUBLE) AS swing_path_tilt,
        CAST(hc_x AS DOUBLE) AS hc_x,
        CAST(hc_y AS DOUBLE) AS hc_y,
        CAST(woba_value AS DOUBLE) AS woba_value,
        CAST(woba_denom AS DOUBLE) AS woba_denom,
        CASE
            WHEN hc_x IS NOT NULL AND hc_y IS NOT NULL
                THEN DEGREES(ATAN2(CAST(hc_x AS DOUBLE) - 125.42, 198.27 - CAST(hc_y AS DOUBLE)))
            ELSE NULL
        END AS spray_angle_deg,
        CAST(home_team AS VARCHAR) AS home_team,
        CAST(away_team AS VARCHAR) AS away_team,
        CAST(game_type AS VARCHAR) AS game_type,
        CAST(source_start_date AS DATE) AS source_start_date,
        CAST(source_end_date AS DATE) AS source_end_date,
        CAST(loaded_at_utc AS VARCHAR) AS loaded_at_utc
    FROM bronze.raw_statcast AS raw
    LEFT JOIN silver.dim_pitch_type AS mapping USING (pitch_type)
    WHERE game_type = 'R'
      AND EXISTS (
          SELECT 1
          FROM metadata.pipeline_ranges AS configured
          WHERE CAST(raw.game_year AS INTEGER) = configured.season
            AND CAST(raw.game_date AS DATE) BETWEEN configured.start_date AND configured.end_date
      )
      AND pitch_type IS NOT NULL
      AND game_pk IS NOT NULL
      AND at_bat_number IS NOT NULL
      AND pitch_number IS NOT NULL
),
enriched AS (
    SELECT
        cleaned.*,
        -- Batter-relative spray angle: flips sign for RHB so positive is pulled
        -- and negative is opposite field for both RHB and LHB.
        CASE
            WHEN spray_angle_deg IS NULL THEN NULL
            WHEN batter_stand = 'R' THEN -spray_angle_deg
            WHEN batter_stand = 'L' THEN spray_angle_deg
            ELSE NULL
        END AS spray_angle_batter_rel,
        CASE
            WHEN bat_speed IS NULL THEN NULL
            WHEN bat_speed >= 75.0 THEN 1
            ELSE 0
        END AS fast_swing_flag,
        CASE
            WHEN batted_ball_flag = 1
             AND launch_speed IS NOT NULL
             AND bat_speed IS NOT NULL
             AND release_speed IS NOT NULL
             AND (1.23 * bat_speed + 0.2116 * release_speed) > 0
                THEN CASE
                    WHEN launch_speed >= 0.80 * (1.23 * bat_speed + 0.2116 * release_speed) THEN 1
                    ELSE 0
                END
            ELSE NULL
        END AS squared_up_flag,
        CASE
            WHEN batted_ball_flag = 1
                THEN CASE WHEN plate_appearance_event = 'home_run' THEN 1 ELSE 0 END
            ELSE NULL
        END AS home_run_flag
    FROM cleaned
)
SELECT
    enriched.*,
    CASE
        WHEN batted_ball_flag = 1
         AND hc_x IS NOT NULL
         AND hc_y IS NOT NULL
         AND launch_angle IS NOT NULL
         AND batter_stand IN ('L', 'R')
            THEN CASE
                WHEN spray_angle_batter_rel >= 15.0 AND launch_angle BETWEEN 10.0 AND 50.0 THEN 1
                ELSE 0
            END
        ELSE NULL
    END AS pull_air_flag,
    CASE
        WHEN squared_up_flag IS NULL OR fast_swing_flag IS NULL THEN NULL
        WHEN squared_up_flag = 1 AND fast_swing_flag = 1 THEN 1
        ELSE 0
    END AS blast_flag
FROM enriched
QUALIFY ROW_NUMBER() OVER (PARTITION BY pitch_id ORDER BY loaded_at_utc DESC) = 1;
