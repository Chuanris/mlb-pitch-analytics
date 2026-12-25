from __future__ import annotations

import argparse
import csv
from pathlib import Path

import duckdb

from src.common import load_config, project_path
from src.observability import observe


CHECKS = [
    ("completed_regular_games_have_pitches", """
        SELECT COUNT(*) = 0 FROM silver.fact_game_context AS context
        WHERE context.game_status IN ('Final', 'Game Over', 'Completed Early')
          AND EXISTS (SELECT 1 FROM metadata.pipeline_ranges AS ranges
                      WHERE context.official_date BETWEEN ranges.start_date AND ranges.end_date)
          AND NOT EXISTS (SELECT 1 FROM silver.fact_pitch AS pitch WHERE pitch.game_pk = context.game_pk)
    """, True),
    ("missing_exit_velocity_is_unknown", """
        SELECT COUNT(*) = 0 FROM silver.fact_pitch
        WHERE batted_ball_flag = 1 AND launch_speed IS NULL AND hard_hit_flag IS NOT NULL
    """, True),
    ("measured_hard_hit_labels_match_threshold", """
        SELECT COUNT(*) = 0 FROM silver.fact_pitch
        WHERE batted_ball_flag = 1 AND launch_speed IS NOT NULL
          AND (hard_hit_flag IS NULL OR hard_hit_flag <> CASE WHEN launch_speed >= 95 THEN 1 ELSE 0 END)
    """, True),
    ("fact_has_rows", "SELECT COUNT(*) > 0 FROM silver.fact_pitch", True),
    (
        "pitch_id_is_unique",
        "SELECT COUNT(*) = COUNT(DISTINCT pitch_id) FROM silver.fact_pitch",
        True,
    ),
    (
        "required_ids_not_null",
        "SELECT COUNT(*) = 0 FROM silver.fact_pitch WHERE game_pk IS NULL OR pitcher_id IS NULL OR batter_id IS NULL",
        True,
    ),
    (
        "count_values_valid",
        "SELECT COUNT(*) = 0 FROM silver.fact_pitch WHERE balls NOT BETWEEN 0 AND 3 OR strikes NOT BETWEEN 0 AND 2",
        True,
    ),
    (
        "whiffs_do_not_exceed_swings",
        "SELECT SUM(whiff_flag) <= SUM(swing_flag) FROM silver.fact_pitch",
        True,
    ),
    (
        "chases_do_not_exceed_out_of_zone_pitches",
        "SELECT SUM(chase_flag) <= SUM(CASE WHEN in_zone_flag = 0 THEN 1 ELSE 0 END) FROM silver.fact_pitch",
        True,
    ),
    (
        "hard_hits_do_not_exceed_batted_balls",
        "SELECT SUM(hard_hit_flag) <= SUM(batted_ball_flag) FROM silver.fact_pitch",
        True,
    ),
    (
        "velocity_range_reasonable",
        "SELECT COUNT(*) = 0 FROM silver.fact_pitch WHERE release_speed IS NOT NULL AND release_speed NOT BETWEEN 20 AND 110",
        True,
    ),
    (
        "configured_seasons_applied",
        """
        SELECT COUNT(*) = 0
        FROM silver.fact_pitch AS pitch
        WHERE NOT EXISTS (
            SELECT 1 FROM metadata.pipeline_ranges AS configured
            WHERE pitch.season = configured.season
        )
        """,
        True,
    ),
    (
        "configured_date_range_applied",
        """
        SELECT COUNT(*) = 0
        FROM silver.fact_pitch AS pitch
        WHERE NOT EXISTS (
            SELECT 1 FROM metadata.pipeline_ranges AS configured
            WHERE pitch.season = configured.season
              AND pitch.game_date BETWEEN configured.start_date AND configured.end_date
        )
        """,
        True,
    ),
    (
        "whiff_training_rows_match_swings",
        """
        SELECT
            (SELECT COUNT(*) FROM gold.training_pitch_whiff)
            =
            (SELECT SUM(swing_flag) FROM silver.fact_pitch)
        """,
        True,
    ),
    (
        "whiff_training_target_is_binary",
        "SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff WHERE target_whiff NOT IN (0, 1) OR target_whiff IS NULL",
        True,
    ),
    (
        "whiff_sequence_uses_prior_pitch_only",
        """
        SELECT COUNT(*) = 0
        FROM gold.training_pitch_whiff
        WHERE previous_pitch_number IS NOT NULL
          AND previous_pitch_number >= pitch_number
        """,
        True,
    ),
    (
        "whiff_training_excludes_outcome_columns",
        """
        SELECT COUNT(*) = 0
        FROM information_schema.columns
        WHERE table_schema = 'gold'
          AND table_name = 'training_pitch_whiff'
          AND column_name IN (
              'pitch_description', 'plate_appearance_event', 'launch_speed',
              'launch_angle', 'bat_speed', 'swing_length', 'miss_distance',
              'estimated_woba', 'delta_run_exp', 'post_home_score',
              'post_away_score', 'pitcher_days_until_next_game'
          )
        """,
        True,
    ),
    (
        "game_context_game_pk_is_unique",
        "SELECT COUNT(*) = COUNT(DISTINCT game_pk) FROM silver.fact_game_context",
        True,
    ),
    (
        "statcast_games_have_context",
        """
        SELECT COUNT(*) = 0
        FROM (SELECT DISTINCT game_pk FROM silver.fact_pitch) AS pitch_games
        LEFT JOIN silver.fact_game_context AS context USING (game_pk)
        WHERE context.game_pk IS NULL
        """,
        True,
    ),
    (
        "game_context_dates_match_statcast",
        """
        SELECT COUNT(*) = 0
        FROM silver.fact_pitch AS pitch
        JOIN silver.fact_game_context AS context USING (game_pk)
        WHERE pitch.game_date <> context.official_date
        """,
        True,
    ),
    (
        "model_weather_coverage_at_least_99_percent",
        """
        SELECT
            COUNT(temperature_f)::DOUBLE / COUNT(*) >= 0.99
            AND COUNT(wind_speed_mph)::DOUBLE / COUNT(*) >= 0.99
            AND COUNT(venue_id)::DOUBLE / COUNT(*) = 1.0
        FROM gold.training_pitch_whiff
        """,
        True,
    ),
    (
        "hard_hit_training_rows_match_batted_balls",
        """
        SELECT
            (SELECT COUNT(*) FROM gold.training_pitch_hard_hit)
            =
            (SELECT COUNT(*) FROM silver.fact_pitch WHERE batted_ball_flag = 1 AND hard_hit_flag IS NOT NULL)
        """,
        True,
    ),
    (
        "hard_hit_training_target_is_binary",
        """
        SELECT COUNT(*) = 0
        FROM gold.training_pitch_hard_hit
        WHERE target_hard_hit NOT IN (0, 1) OR target_hard_hit IS NULL
        """,
        True,
    ),
    (
        "hard_hit_training_excludes_contact_outcomes",
        """
        SELECT COUNT(*) = 0
        FROM information_schema.columns
        WHERE table_schema = 'gold'
          AND table_name = 'training_pitch_hard_hit'
          AND column_name IN (
              'launch_speed', 'launch_angle', 'bat_speed', 'swing_length',
              'miss_distance', 'estimated_woba', 'delta_run_exp',
              'pitch_description', 'plate_appearance_event'
          )
        """,
        True,
    ),
    (
        "whiff_rolling_features_are_pregame_constant",
        """
        SELECT COUNT(*) = 0
        FROM (
            SELECT game_pk, pitcher_id
            FROM gold.training_pitch_whiff
            GROUP BY game_pk, pitcher_id
            HAVING COUNT(DISTINCT pitcher_swings_prior_200) > 1
                OR COUNT(DISTINCT pitcher_whiff_rate_prior_200_swings) > 1
            UNION ALL
            SELECT game_pk, batter_id
            FROM gold.training_pitch_whiff
            GROUP BY game_pk, batter_id
            HAVING COUNT(DISTINCT batter_swings_prior_50) > 1
                OR COUNT(DISTINCT batter_whiff_rate_prior_50_swings) > 1
        ) AS changed_within_game
        """,
        True,
    ),
    (
        "hard_hit_rolling_features_are_pregame_constant",
        """
        SELECT COUNT(*) = 0
        FROM (
            SELECT game_pk, pitcher_id
            FROM gold.training_pitch_hard_hit
            GROUP BY game_pk, pitcher_id
            HAVING COUNT(DISTINCT pitcher_batted_balls_prior_200) > 1
                OR COUNT(DISTINCT pitcher_hard_hit_rate_allowed_prior_200_batted_balls) > 1
            UNION ALL
            SELECT game_pk, batter_id
            FROM gold.training_pitch_hard_hit
            GROUP BY game_pk, batter_id
            HAVING COUNT(DISTINCT batter_batted_balls_prior_50) > 1
                OR COUNT(DISTINCT batter_hard_hit_rate_prior_50_batted_balls) > 1
        ) AS changed_within_game
        """,
        True,
    ),
    (
        "rolling_event_counts_respect_windows",
        """
        SELECT
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff
             WHERE pitcher_swings_prior_200 NOT BETWEEN 0 AND 200
                OR batter_swings_prior_50 NOT BETWEEN 0 AND 50)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit
             WHERE pitcher_batted_balls_prior_200 NOT BETWEEN 0 AND 200
                OR batter_batted_balls_prior_50 NOT BETWEEN 0 AND 50)
        """,
        True,
    ),
    (
        "rolling_rates_are_valid_probabilities",
        """
        SELECT
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff
             WHERE pitcher_whiff_rate_prior_200_swings NOT BETWEEN 0 AND 1
                OR pitcher_whiff_rate_prior_14d NOT BETWEEN 0 AND 1
                OR pitcher_whiff_rate_prior_30d NOT BETWEEN 0 AND 1
                OR batter_whiff_rate_prior_50_swings NOT BETWEEN 0 AND 1
                OR batter_whiff_rate_prior_14d NOT BETWEEN 0 AND 1
                OR batter_whiff_rate_prior_30d NOT BETWEEN 0 AND 1)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit
             WHERE pitcher_hard_hit_rate_allowed_prior_200_batted_balls NOT BETWEEN 0 AND 1
                OR pitcher_hard_hit_rate_allowed_prior_14d NOT BETWEEN 0 AND 1
                OR pitcher_hard_hit_rate_allowed_prior_30d NOT BETWEEN 0 AND 1
                OR batter_hard_hit_rate_prior_50_batted_balls NOT BETWEEN 0 AND 1
                OR batter_hard_hit_rate_prior_14d NOT BETWEEN 0 AND 1
                OR batter_hard_hit_rate_prior_30d NOT BETWEEN 0 AND 1)
        """,
        True,
    ),
    (
        "rolling_history_excludes_first_observed_player_game",
        """
        WITH
        whiff_pitcher_first AS (
            SELECT pitcher_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_whiff GROUP BY pitcher_id
        ),
        whiff_batter_first AS (
            SELECT batter_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_whiff GROUP BY batter_id
        ),
        hard_hit_pitcher_first AS (
            SELECT pitcher_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_hard_hit GROUP BY pitcher_id
        ),
        hard_hit_batter_first AS (
            SELECT batter_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_hard_hit GROUP BY batter_id
        )
        SELECT
            (SELECT COUNT(*) = 0
             FROM gold.training_pitch_whiff AS training
             JOIN whiff_pitcher_first AS first USING (pitcher_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.pitcher_swings_prior_200 <> 0)
            AND
            (SELECT COUNT(*) = 0
             FROM gold.training_pitch_whiff AS training
             JOIN whiff_batter_first AS first USING (batter_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.batter_swings_prior_50 <> 0)
            AND
            (SELECT COUNT(*) = 0
             FROM gold.training_pitch_hard_hit AS training
             JOIN hard_hit_pitcher_first AS first USING (pitcher_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.pitcher_batted_balls_prior_200 <> 0)
            AND
            (SELECT COUNT(*) = 0
             FROM gold.training_pitch_hard_hit AS training
             JOIN hard_hit_batter_first AS first USING (batter_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.batter_batted_balls_prior_50 <> 0)
        """,
        True,
    ),
    (
        "pitch_type_and_matchup_features_are_pregame_constant",
        """
        SELECT COUNT(*) = 0
        FROM (
            SELECT game_pk, pitcher_id, pitch_type
            FROM gold.training_pitch_whiff
            GROUP BY game_pk, pitcher_id, pitch_type
            HAVING COUNT(DISTINCT pitcher_pitch_type_swings_prior_100) > 1
                OR COUNT(DISTINCT pitcher_pitch_type_whiff_rate_prior_100_swings) > 1
            UNION ALL
            SELECT game_pk, pitcher_id, batter_id
            FROM gold.training_pitch_whiff
            GROUP BY game_pk, pitcher_id, batter_id
            HAVING COUNT(DISTINCT matchup_swings_prior_30) > 1
                OR COUNT(DISTINCT matchup_whiff_rate_prior_30_swings) > 1
            UNION ALL
            SELECT game_pk, batter_id, pitch_type
            FROM gold.training_pitch_hard_hit
            GROUP BY game_pk, batter_id, pitch_type
            HAVING COUNT(DISTINCT batter_pitch_type_batted_balls_prior_30) > 1
                OR COUNT(DISTINCT batter_pitch_type_hard_hit_rate_prior_30_batted_balls) > 1
            UNION ALL
            SELECT game_pk, pitcher_id, batter_id
            FROM gold.training_pitch_hard_hit
            GROUP BY game_pk, pitcher_id, batter_id
            HAVING COUNT(DISTINCT matchup_batted_balls_prior_20) > 1
                OR COUNT(DISTINCT matchup_hard_hit_rate_prior_20_batted_balls) > 1
        ) AS changed_within_game
        """,
        True,
    ),
    (
        "pitch_type_and_matchup_windows_are_bounded",
        """
        SELECT
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff
             WHERE pitcher_pitch_type_swings_prior_100 NOT BETWEEN 0 AND 100
                OR batter_pitch_type_swings_prior_30 NOT BETWEEN 0 AND 30
                OR matchup_swings_prior_30 NOT BETWEEN 0 AND 30)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit
             WHERE pitcher_pitch_type_batted_balls_prior_100 NOT BETWEEN 0 AND 100
                OR batter_pitch_type_batted_balls_prior_30 NOT BETWEEN 0 AND 30
                OR matchup_batted_balls_prior_20 NOT BETWEEN 0 AND 20)
        """,
        True,
    ),
    (
        "pitch_type_and_matchup_rates_are_valid_probabilities",
        """
        SELECT
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff
             WHERE pitcher_pitch_type_whiff_rate_prior_100_swings NOT BETWEEN 0 AND 1
                OR pitcher_pitch_type_whiff_rate_prior_30d NOT BETWEEN 0 AND 1
                OR batter_pitch_type_whiff_rate_prior_30_swings NOT BETWEEN 0 AND 1
                OR batter_pitch_type_whiff_rate_prior_30d NOT BETWEEN 0 AND 1
                OR matchup_whiff_rate_prior_30_swings NOT BETWEEN 0 AND 1)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit
             WHERE pitcher_pitch_type_hard_hit_rate_allowed_prior_100_batted_balls NOT BETWEEN 0 AND 1
                OR pitcher_pitch_type_hard_hit_rate_allowed_prior_30d NOT BETWEEN 0 AND 1
                OR batter_pitch_type_hard_hit_rate_prior_30_batted_balls NOT BETWEEN 0 AND 1
                OR batter_pitch_type_hard_hit_rate_prior_30d NOT BETWEEN 0 AND 1
                OR matchup_hard_hit_rate_prior_20_batted_balls NOT BETWEEN 0 AND 1)
        """,
        True,
    ),
    (
        "pitch_type_and_matchup_history_excludes_first_group_game",
        """
        WITH
        whiff_pitch_type_first AS (
            SELECT pitcher_id, pitch_type, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_whiff GROUP BY pitcher_id, pitch_type
        ),
        whiff_matchup_first AS (
            SELECT pitcher_id, batter_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_whiff GROUP BY pitcher_id, batter_id
        ),
        hard_hit_pitch_type_first AS (
            SELECT batter_id, pitch_type, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_hard_hit GROUP BY batter_id, pitch_type
        ),
        hard_hit_matchup_first AS (
            SELECT pitcher_id, batter_id, MIN(game_datetime_utc) AS first_time
            FROM gold.training_pitch_hard_hit GROUP BY pitcher_id, batter_id
        )
        SELECT
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff AS training
             JOIN whiff_pitch_type_first AS first USING (pitcher_id, pitch_type)
             WHERE training.game_datetime_utc = first.first_time
               AND training.pitcher_pitch_type_swings_prior_100 <> 0)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_whiff AS training
             JOIN whiff_matchup_first AS first USING (pitcher_id, batter_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.matchup_swings_prior_30 <> 0)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit AS training
             JOIN hard_hit_pitch_type_first AS first USING (batter_id, pitch_type)
             WHERE training.game_datetime_utc = first.first_time
               AND training.batter_pitch_type_batted_balls_prior_30 <> 0)
            AND
            (SELECT COUNT(*) = 0 FROM gold.training_pitch_hard_hit AS training
             JOIN hard_hit_matchup_first AS first USING (pitcher_id, batter_id)
             WHERE training.game_datetime_utc = first.first_time
               AND training.matchup_batted_balls_prior_20 <> 0)
        """,
        True,
    ),
    (
        "run_value_training_rows_match_non_null_delta_run_exp",
        """
        SELECT
            (SELECT COUNT(*) FROM gold.training_pitch_run_value)
            =
            (SELECT COUNT(*) FROM silver.fact_pitch WHERE delta_run_exp IS NOT NULL)
        """,
        True,
    ),
    (
        "run_value_training_target_not_null",
        "SELECT COUNT(*) = 0 FROM gold.training_pitch_run_value WHERE target_run_exp IS NULL",
        True,
    ),
    (
        "run_value_training_excludes_outcome_columns",
        """
        SELECT COUNT(*) = 0
        FROM information_schema.columns
        WHERE table_schema = 'gold'
          AND table_name = 'training_pitch_run_value'
          AND column_name IN (
              'pitch_description', 'plate_appearance_event', 'launch_speed',
              'launch_angle', 'bat_speed', 'swing_length', 'miss_distance',
              'estimated_woba', 'delta_run_exp', 'post_home_score',
              'post_away_score', 'pitcher_days_until_next_game',
              'swing_flag', 'whiff_flag', 'batted_ball_flag', 'hard_hit_flag'
          )
        """,
        True,
    ),
    (
        "pregame_fastball_baseline_is_constant_within_game",
        """
        SELECT COUNT(*) = 0
        FROM (
            SELECT game_pk, pitcher_id
            FROM gold.pitch_model_features
            GROUP BY game_pk, pitcher_id
            HAVING
                (MAX(release_speed - velo_diff_vs_ff) - MIN(release_speed - velo_diff_vs_ff)) > 1e-9
                OR (MAX(vertical_movement - ivb_diff_vs_ff) - MIN(vertical_movement - ivb_diff_vs_ff)) > 1e-9
                OR (MAX(pfx_x_arm_side - hb_diff_vs_ff) - MIN(pfx_x_arm_side - hb_diff_vs_ff)) > 1e-9
                OR (
                    COUNT(*) FILTER (WHERE release_speed IS NOT NULL AND velo_diff_vs_ff IS NULL) > 0
                    AND COUNT(*) FILTER (WHERE velo_diff_vs_ff IS NOT NULL) > 0
                )
                OR (
                    COUNT(*) FILTER (WHERE vertical_movement IS NOT NULL AND ivb_diff_vs_ff IS NULL) > 0
                    AND COUNT(*) FILTER (WHERE ivb_diff_vs_ff IS NOT NULL) > 0
                )
                OR (
                    COUNT(*) FILTER (WHERE pfx_x_arm_side IS NOT NULL AND hb_diff_vs_ff IS NULL) > 0
                    AND COUNT(*) FILTER (WHERE hb_diff_vs_ff IS NOT NULL) > 0
                )
        ) AS changed_within_game
        """,
        True,
    ),
    (
        "pregame_fastball_baseline_excludes_first_observed_pitcher_game",
        """
        WITH pitcher_first AS (
            SELECT
                pitcher_id,
                game_pk AS first_game_pk
            FROM (
                SELECT DISTINCT
                    pitcher_id,
                    game_pk,
                    COALESCE(game_datetime_utc, CAST(game_date AS TIMESTAMPTZ)) AS effective_game_ts
                FROM gold.pitch_model_features
            )
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY pitcher_id
                ORDER BY effective_game_ts, game_pk
            ) = 1
        )
        SELECT COUNT(*) = 0
        FROM gold.pitch_model_features AS features
        JOIN pitcher_first USING (pitcher_id)
        WHERE features.game_pk = pitcher_first.first_game_pk
          AND (
              features.velo_diff_vs_ff IS NOT NULL
              OR features.ivb_diff_vs_ff IS NOT NULL
              OR features.hb_diff_vs_ff IS NOT NULL
          )
        """,
        True,
    ),
    (
        "physics_handedness_flags_and_mirroring_valid",
        """
        SELECT COUNT(*) = 0
        FROM silver.fact_pitch
        WHERE (
            batter_stand IN ('L', 'R')
            AND pitcher_throws IN ('L', 'R')
            AND same_hand_flag <> CASE WHEN batter_stand = pitcher_throws THEN 1 ELSE 0 END
        )
           OR (batter_stand = 'L' AND plate_x IS NOT NULL AND ABS(plate_x_batter_rel + plate_x) > 1e-9)
           OR (batter_stand = 'R' AND plate_x IS NOT NULL AND ABS(plate_x_batter_rel - plate_x) > 1e-9)
           OR (pitcher_throws = 'L' AND horizontal_movement IS NOT NULL AND ABS(pfx_x_arm_side + horizontal_movement) > 1e-9)
           OR (pitcher_throws = 'R' AND horizontal_movement IS NOT NULL AND ABS(pfx_x_arm_side - horizontal_movement) > 1e-9)
        """,
        True,
    ),
    (
        "pitcher_training_tables_exclude_hitter_tracking_columns",
        """
        SELECT COUNT(*) = 0
        FROM information_schema.columns
        WHERE table_schema = 'gold'
          AND table_name IN (
              'pitch_model_features',
              'training_pitch_whiff',
              'training_pitch_hard_hit',
              'training_pitch_run_value'
          )
          AND column_name IN (
              'bat_speed', 'swing_length', 'attack_angle', 'attack_direction',
              'swing_path_tilt', 'hc_x', 'hc_y', 'woba_value', 'woba_denom',
              'spray_angle_deg', 'spray_angle_batter_rel', 'pull_air_flag',
              'fast_swing_flag', 'squared_up_flag', 'blast_flag', 'home_run_flag'
          )
        """,
        True,
    ),
    (
        "hitter_spray_mirroring_valid",
        """
        SELECT COUNT(*) = 0
        FROM silver.fact_pitch
        WHERE (
            batter_stand = 'R'
            AND spray_angle_deg IS NOT NULL
            AND (spray_angle_batter_rel IS NULL OR ABS(spray_angle_batter_rel + spray_angle_deg) > 1e-9)
        )
           OR (
            batter_stand = 'L'
            AND spray_angle_deg IS NOT NULL
            AND (spray_angle_batter_rel IS NULL OR ABS(spray_angle_batter_rel - spray_angle_deg) > 1e-9)
        )
           OR (spray_angle_deg IS NULL AND spray_angle_batter_rel IS NOT NULL)
           OR (
            NOT COALESCE(batter_stand IN ('L', 'R'), FALSE)
            AND spray_angle_batter_rel IS NOT NULL
        )
           OR (
            batted_ball_flag = 1 AND hc_x IS NOT NULL AND hc_y IS NOT NULL
            AND launch_angle IS NOT NULL AND batter_stand IN ('L', 'R')
            AND (
                pull_air_flag IS NULL
                OR pull_air_flag <> CASE
                    WHEN spray_angle_batter_rel >= 15.0 AND launch_angle BETWEEN 10.0 AND 50.0 THEN 1
                    ELSE 0
                END
            )
        )
           OR (
            NOT COALESCE(
                batted_ball_flag = 1 AND hc_x IS NOT NULL AND hc_y IS NOT NULL
                AND launch_angle IS NOT NULL AND batter_stand IN ('L', 'R'),
                FALSE
            )
            AND pull_air_flag IS NOT NULL
        )
           OR (bat_speed IS NULL AND fast_swing_flag IS NOT NULL)
           OR (
            bat_speed IS NOT NULL
            AND (fast_swing_flag IS NULL OR fast_swing_flag <> CASE WHEN bat_speed >= 75.0 THEN 1 ELSE 0 END)
        )
           OR (
            batted_ball_flag = 1 AND launch_speed IS NOT NULL AND bat_speed IS NOT NULL
            AND release_speed IS NOT NULL AND (1.23 * bat_speed + 0.2116 * release_speed) > 0
            AND (
                squared_up_flag IS NULL
                OR squared_up_flag <> CASE
                    WHEN launch_speed >= 0.80 * (1.23 * bat_speed + 0.2116 * release_speed) THEN 1
                    ELSE 0
                END
            )
        )
           OR (
            NOT COALESCE(
                batted_ball_flag = 1 AND launch_speed IS NOT NULL AND bat_speed IS NOT NULL
                AND release_speed IS NOT NULL AND (1.23 * bat_speed + 0.2116 * release_speed) > 0,
                FALSE
            )
            AND squared_up_flag IS NOT NULL
        )
           OR ((squared_up_flag IS NULL OR fast_swing_flag IS NULL) AND blast_flag IS NOT NULL)
           OR (
            squared_up_flag IS NOT NULL AND fast_swing_flag IS NOT NULL
            AND (blast_flag IS NULL OR blast_flag <> CASE WHEN squared_up_flag = 1 AND fast_swing_flag = 1 THEN 1 ELSE 0 END)
        )
           OR (
            batted_ball_flag = 1
            AND (home_run_flag IS NULL OR home_run_flag <> CASE WHEN plate_appearance_event = 'home_run' THEN 1 ELSE 0 END)
        )
           OR (batted_ball_flag <> 1 AND home_run_flag IS NOT NULL)
        """,
        True,
    ),
    (
        "hitter_pregame_rolling_constant_within_game_and_null_on_first_game",
        """
        WITH changed_within_game AS (
            SELECT batter_id, game_pk
            FROM gold.training_hitter_process
            GROUP BY batter_id, game_pk
            HAVING
                COUNT(DISTINCT batter_swings_prior_100) > 1
                OR (COUNT(batter_swings_prior_100) > 0 AND COUNT(batter_swings_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_bat_speed_prior_100) > 1
                OR (COUNT(batter_bat_speed_prior_100) > 0 AND COUNT(batter_bat_speed_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_swing_length_prior_100) > 1
                OR (COUNT(batter_swing_length_prior_100) > 0 AND COUNT(batter_swing_length_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_attack_angle_prior_100) > 1
                OR (COUNT(batter_attack_angle_prior_100) > 0 AND COUNT(batter_attack_angle_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_fast_swing_rate_prior_100) > 1
                OR (COUNT(batter_fast_swing_rate_prior_100) > 0 AND COUNT(batter_fast_swing_rate_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_contact_rate_prior_100) > 1
                OR (COUNT(batter_contact_rate_prior_100) > 0 AND COUNT(batter_contact_rate_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_chase_rate_prior_100) > 1
                OR (COUNT(batter_chase_rate_prior_100) > 0 AND COUNT(batter_chase_rate_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_bbe_prior_100) > 1
                OR (COUNT(batter_bbe_prior_100) > 0 AND COUNT(batter_bbe_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_pull_air_rate_prior_100) > 1
                OR (COUNT(batter_pull_air_rate_prior_100) > 0 AND COUNT(batter_pull_air_rate_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_squared_up_rate_prior_100) > 1
                OR (COUNT(batter_squared_up_rate_prior_100) > 0 AND COUNT(batter_squared_up_rate_prior_100) < COUNT(*))
                OR COUNT(DISTINCT batter_xwoba_prior_100) > 1
                OR (COUNT(batter_xwoba_prior_100) > 0 AND COUNT(batter_xwoba_prior_100) < COUNT(*))
        ),
        batter_first AS (
            SELECT
                batter_id,
                game_pk AS first_game_pk
            FROM (
                SELECT DISTINCT
                    batter_id,
                    game_pk,
                    COALESCE(game_datetime_utc, CAST(game_date AS TIMESTAMPTZ)) AS effective_game_ts
                FROM gold.training_hitter_process
            )
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY batter_id
                ORDER BY effective_game_ts, game_pk
            ) = 1
        ),
        first_game_violations AS (
            SELECT training.pitch_id
            FROM gold.training_hitter_process AS training
            JOIN batter_first USING (batter_id)
            WHERE training.game_pk = batter_first.first_game_pk
              AND (
                  training.batter_swings_prior_100 IS NULL
                  OR training.batter_swings_prior_100 <> 0
                  OR training.batter_bbe_prior_100 IS NULL
                  OR training.batter_bbe_prior_100 <> 0
                  OR training.batter_bat_speed_prior_100 IS NOT NULL
                  OR training.batter_swing_length_prior_100 IS NOT NULL
                  OR training.batter_attack_angle_prior_100 IS NOT NULL
                  OR training.batter_fast_swing_rate_prior_100 IS NOT NULL
                  OR training.batter_contact_rate_prior_100 IS NOT NULL
                  OR training.batter_chase_rate_prior_100 IS NOT NULL
                  OR training.batter_pull_air_rate_prior_100 IS NOT NULL
                  OR training.batter_squared_up_rate_prior_100 IS NOT NULL
                  OR training.batter_xwoba_prior_100 IS NOT NULL
              )
        ),
        bounds_violations AS (
            SELECT pitch_id
            FROM gold.training_hitter_process
            WHERE batter_swings_prior_100 NOT BETWEEN 0 AND 100
               OR batter_bbe_prior_100 NOT BETWEEN 0 AND 100
        )
        SELECT
            (SELECT COUNT(*) FROM changed_within_game)
            + (SELECT COUNT(*) FROM first_game_violations)
            + (SELECT COUNT(*) FROM bounds_violations)
            = 0
        """,
        True,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic data-quality checks.")
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument("--policy", default="config/observability.json")
    args = parser.parse_args()

    config = load_config(args.config)
    database_path = project_path(config["paths"]["database"])
    outputs_dir = project_path(config["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    observation = observe(config, load_config(args.policy), checks=CHECKS)
    results = observation["quality_checks"]
    report_path = outputs_dir / "data_quality_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["check_name", "status", "observed", "expected"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Observation {observation['run_id']}: {observation['status']}")
    for alert in observation["alerts"]:
        print(f"ALERT | {alert['check']} | {alert['detail']} | {alert['action']}")
    if observation["exit_code"]:
        raise SystemExit(observation["exit_code"])
    connection = duckdb.connect(str(database_path), read_only=True)

    profile = connection.execute(
        """
        SELECT
            COUNT(*) AS pitch_rows,
            COUNT(DISTINCT game_pk) AS games,
            COUNT(DISTINCT pitcher_id) AS pitchers,
            MIN(game_date) AS first_game_date,
            MAX(game_date) AS last_game_date
        FROM silver.fact_pitch
        """
    ).fetchone()
    coverage = connection.execute("""
        SELECT season, SUM(batted_ball_flag) AS batted_balls,
               COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND launch_speed IS NOT NULL) AS measured_batted_balls,
               COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND launch_speed IS NULL) AS missing_exit_velocity,
               COUNT(*) FILTER (WHERE batted_ball_flag = 1 AND launch_speed IS NOT NULL)::DOUBLE
                 / NULLIF(SUM(batted_ball_flag), 0) AS measurement_coverage
        FROM silver.fact_pitch GROUP BY season ORDER BY season
    """).fetchdf()
    coverage.to_csv(outputs_dir / "measurement_coverage.csv", index=False)
    connection.close()

    print(
        "Profile | "
        f"pitches={profile[0]:,}, games={profile[1]:,}, pitchers={profile[2]:,}, "
        f"dates={profile[3]} to {profile[4]}"
    )
    for result in results:
        print(f"{result['status']:4} | {result['check_name']}")

if __name__ == "__main__":
    main()
