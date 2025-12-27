"""
Feature Engineering Pipeline
============================

Comprehensive feature engineering for dermatological analysis.
Includes 72+ engineered features with patient-level normalization.
"""

import numpy as np
import pandas as pd
import polars as pl
from typing import List, Tuple, Optional
from scipy.stats import zscore


class FeatureEngineering:
    """
    Feature engineering pipeline combining techniques from all top solutions.
    
    Creates:
    - Raw numerical features (32 columns)
    - Derived features (40+ columns)
    - Patient-normalized z-scores
    - Anatomical-site-normalized features
    """
    
    # Raw numerical columns from metadata
    NUM_COLS = [
        "age_approx",
        "clin_size_long_diam_mm",
        "tbp_lv_A", "tbp_lv_Aext",
        "tbp_lv_B", "tbp_lv_Bext",
        "tbp_lv_C", "tbp_lv_Cext",
        "tbp_lv_H", "tbp_lv_Hext",
        "tbp_lv_L", "tbp_lv_Lext",
        "tbp_lv_areaMM2",
        "tbp_lv_area_perim_ratio",
        "tbp_lv_color_std_mean",
        "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL",
        "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm",
        "tbp_lv_eccentricity",
        "tbp_lv_minorAxisMM",
        "tbp_lv_nevi_confidence",
        "tbp_lv_norm_border", "tbp_lv_norm_color",
        "tbp_lv_perimeterMM",
        "tbp_lv_radial_color_std_max",
        "tbp_lv_stdL", "tbp_lv_stdLExt",
        "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle",
        "tbp_lv_x", "tbp_lv_y", "tbp_lv_z",
    ]
    
    # Derived feature names
    DERIVED_COLS = [
        "lesion_size_ratio",
        "lesion_shape_index",
        "hue_contrast",
        "luminance_contrast",
        "lesion_color_difference",
        "border_complexity",
        "color_uniformity",
        "position_distance_3d",
        "perimeter_to_area_ratio",
        "area_to_perimeter_ratio",
        "lesion_visibility_score",
        "symmetry_border_consistency",
        "consistency_symmetry_border",
        "color_consistency",
        "consistency_color",
        "size_age_interaction",
        "hue_color_std_interaction",
        "lesion_severity_index",
        "shape_complexity_index",
        "color_contrast_index",
        "log_lesion_area",
        "normalized_lesion_size",
        "mean_hue_difference",
        "std_dev_contrast",
        "color_shape_composite_index",
        "lesion_orientation_3d",
        "overall_color_difference",
        "symmetry_perimeter_interaction",
        "comprehensive_lesion_index",
        "color_variance_ratio",
        "border_color_interaction",
        "border_color_interaction_2",
        "size_color_contrast_ratio",
        "age_normalized_nevi_confidence",
        "age_normalized_nevi_confidence_2",
        "color_asymmetry_index",
        "volume_approximation_3d",
        "color_range",
        "shape_color_consistency",
        "border_length_ratio",
        "age_size_symmetry_index",
        "index_age_size_symmetry",
    ]
    
    # Categorical columns
    CAT_COLS = [
        "sex",
        "anatom_site_general",
        "tbp_tile_type",
        "tbp_lv_location",
        "tbp_lv_location_simple",
    ]
    
    def __init__(self, eps: float = 1e-5):
        """
        Args:
            eps: Small constant to prevent division by zero
        """
        self.eps = eps
        self.feature_cols: List[str] = []
        self._fitted = False
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering transformations.
        
        Args:
            df: Raw metadata DataFrame
            
        Returns:
            Transformed DataFrame with all features
        """
        # Use Polars for fast operations
        df_pl = self._to_polars(df)
        
        # Apply transformations
        df_pl = self._handle_missing(df_pl)
        df_pl = self._create_derived_features(df_pl)
        df_pl = self._create_patient_norm_features(df_pl)
        df_pl = self._create_special_features(df_pl)
        df_pl = self._encode_categoricals(df_pl)
        
        # Convert back to pandas
        result = df_pl.to_pandas()
        
        # Store feature columns
        self._build_feature_cols()
        self._fitted = True
        
        # Clean up NaN/Inf values in feature columns (CRITICAL for stability)
        for col in self.feature_cols:
            if col in result.columns:
                result[col] = result[col].replace([np.inf, -np.inf], np.nan)
                # Use MEDIAN instead of 0 to preserve feature distribution!
                col_median = result[col].median()
                if pd.isna(col_median):
                    col_median = 0.0  # Fallback only if entire column is NaN
                result[col] = result[col].fillna(col_median)
                # Clip extreme values to prevent gradient explosion
                result[col] = result[col].clip(-100, 100)  # Tighter clipping
        
        return result
    
    def _to_polars(self, df: pd.DataFrame) -> pl.DataFrame:
        """Convert pandas to polars DataFrame."""
        return pl.from_pandas(df)
    
    def _handle_missing(self, df: pl.DataFrame) -> pl.DataFrame:
        """Handle missing values."""
        return (
            df
            .with_columns(
                pl.col("age_approx").cast(pl.String).str.replace("NA", "").cast(pl.Float64),
            )
            .with_columns(
                pl.col(pl.Float64).fill_nan(pl.col(pl.Float64).median()),
            )
        )
    
    def _create_derived_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Create derived features from raw columns."""
        eps = self.eps
        
        return (
            df
            # Basic ratios and indices
            .with_columns(
                lesion_size_ratio=pl.col("tbp_lv_minorAxisMM") / pl.col("clin_size_long_diam_mm"),
                lesion_shape_index=pl.col("tbp_lv_areaMM2") / (pl.col("tbp_lv_perimeterMM") ** 2),
                hue_contrast=(pl.col("tbp_lv_H") - pl.col("tbp_lv_Hext")).abs(),
                luminance_contrast=(pl.col("tbp_lv_L") - pl.col("tbp_lv_Lext")).abs(),
                lesion_color_difference=(
                    pl.col("tbp_lv_deltaA") ** 2 + 
                    pl.col("tbp_lv_deltaB") ** 2 + 
                    pl.col("tbp_lv_deltaL") ** 2
                ).sqrt(),
                border_complexity=pl.col("tbp_lv_norm_border") + pl.col("tbp_lv_symm_2axis"),
                color_uniformity=pl.col("tbp_lv_color_std_mean") / (pl.col("tbp_lv_radial_color_std_max") + eps),
            )
            # Spatial features
            .with_columns(
                position_distance_3d=(
                    pl.col("tbp_lv_x") ** 2 + 
                    pl.col("tbp_lv_y") ** 2 + 
                    pl.col("tbp_lv_z") ** 2
                ).sqrt(),
                perimeter_to_area_ratio=pl.col("tbp_lv_perimeterMM") / pl.col("tbp_lv_areaMM2"),
                area_to_perimeter_ratio=pl.col("tbp_lv_areaMM2") / pl.col("tbp_lv_perimeterMM"),
                lesion_visibility_score=pl.col("tbp_lv_deltaLBnorm") + pl.col("tbp_lv_norm_color"),
                symmetry_border_consistency=pl.col("tbp_lv_symm_2axis") * pl.col("tbp_lv_norm_border"),
                consistency_symmetry_border=(
                    pl.col("tbp_lv_symm_2axis") * pl.col("tbp_lv_norm_border") / 
                    (pl.col("tbp_lv_symm_2axis") + pl.col("tbp_lv_norm_border") + eps)
                ),
            )
            # Color features
            .with_columns(
                color_consistency=pl.col("tbp_lv_stdL") / (pl.col("tbp_lv_Lext") + eps),
                consistency_color=(
                    pl.col("tbp_lv_stdL") * pl.col("tbp_lv_Lext") / 
                    (pl.col("tbp_lv_stdL") + pl.col("tbp_lv_Lext") + eps)
                ),
                size_age_interaction=pl.col("clin_size_long_diam_mm") * pl.col("age_approx"),
                hue_color_std_interaction=pl.col("tbp_lv_H") * pl.col("tbp_lv_color_std_mean"),
                lesion_severity_index=(
                    pl.col("tbp_lv_norm_border") + 
                    pl.col("tbp_lv_norm_color") + 
                    pl.col("tbp_lv_eccentricity")
                ) / 3,
                shape_complexity_index=pl.col("border_complexity") + pl.col("lesion_shape_index"),
                color_contrast_index=(
                    pl.col("tbp_lv_deltaA") + 
                    pl.col("tbp_lv_deltaB") + 
                    pl.col("tbp_lv_deltaL") + 
                    pl.col("tbp_lv_deltaLBnorm")
                ),
            )
            # Logarithmic and normalized features
            .with_columns(
                log_lesion_area=(pl.col("tbp_lv_areaMM2") + 1).log(),
                normalized_lesion_size=pl.col("clin_size_long_diam_mm") / (pl.col("age_approx") + eps),
                mean_hue_difference=(pl.col("tbp_lv_H") + pl.col("tbp_lv_Hext")) / 2,
                std_dev_contrast=(
                    (
                        pl.col("tbp_lv_deltaA") ** 2 + 
                        pl.col("tbp_lv_deltaB") ** 2 + 
                        pl.col("tbp_lv_deltaL") ** 2
                    ) / 3
                ).sqrt(),
                color_shape_composite_index=(
                    pl.col("tbp_lv_color_std_mean") + 
                    pl.col("tbp_lv_area_perim_ratio") + 
                    pl.col("tbp_lv_symm_2axis")
                ) / 3,
                lesion_orientation_3d=pl.arctan2(pl.col("tbp_lv_y"), pl.col("tbp_lv_x")),
                overall_color_difference=(
                    pl.col("tbp_lv_deltaA") + 
                    pl.col("tbp_lv_deltaB") + 
                    pl.col("tbp_lv_deltaL")
                ) / 3,
            )
            # Interaction features
            .with_columns(
                symmetry_perimeter_interaction=pl.col("tbp_lv_symm_2axis") * pl.col("tbp_lv_perimeterMM"),
                comprehensive_lesion_index=(
                    pl.col("tbp_lv_area_perim_ratio") + 
                    pl.col("tbp_lv_eccentricity") + 
                    pl.col("tbp_lv_norm_color") + 
                    pl.col("tbp_lv_symm_2axis")
                ) / 4,
                color_variance_ratio=pl.col("tbp_lv_color_std_mean") / (pl.col("tbp_lv_stdLExt") + eps),
                border_color_interaction=pl.col("tbp_lv_norm_border") * pl.col("tbp_lv_norm_color"),
                border_color_interaction_2=(
                    pl.col("tbp_lv_norm_border") * pl.col("tbp_lv_norm_color") / 
                    (pl.col("tbp_lv_norm_border") + pl.col("tbp_lv_norm_color") + eps)
                ),
                size_color_contrast_ratio=pl.col("clin_size_long_diam_mm") / (pl.col("tbp_lv_deltaLBnorm") + eps),
                age_normalized_nevi_confidence=pl.col("tbp_lv_nevi_confidence") / (pl.col("age_approx") + eps),
                age_normalized_nevi_confidence_2=(
                    pl.col("clin_size_long_diam_mm") ** 2 + pl.col("age_approx") ** 2
                ).sqrt(),
                color_asymmetry_index=pl.col("tbp_lv_radial_color_std_max") * pl.col("tbp_lv_symm_2axis"),
            )
            # 3D features
            .with_columns(
                volume_approximation_3d=(
                    pl.col("tbp_lv_areaMM2") * 
                    (pl.col("tbp_lv_x") ** 2 + pl.col("tbp_lv_y") ** 2 + pl.col("tbp_lv_z") ** 2).sqrt()
                ),
                color_range=(
                    (pl.col("tbp_lv_L") - pl.col("tbp_lv_Lext")).abs() + 
                    (pl.col("tbp_lv_A") - pl.col("tbp_lv_Aext")).abs() + 
                    (pl.col("tbp_lv_B") - pl.col("tbp_lv_Bext")).abs()
                ),
                shape_color_consistency=pl.col("tbp_lv_eccentricity") * pl.col("tbp_lv_color_std_mean"),
                border_length_ratio=(
                    pl.col("tbp_lv_perimeterMM") / 
                    (2 * np.pi * (pl.col("tbp_lv_areaMM2") / np.pi).sqrt())
                ),
                age_size_symmetry_index=(
                    pl.col("age_approx") * 
                    pl.col("clin_size_long_diam_mm") * 
                    pl.col("tbp_lv_symm_2axis")
                ),
                index_age_size_symmetry=(
                    pl.col("age_approx") * 
                    pl.col("tbp_lv_areaMM2") * 
                    pl.col("tbp_lv_symm_2axis")
                ),
            )
        )
    
    def _create_patient_norm_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Create patient-normalized z-score features."""
        eps = self.eps
        all_num_cols = self.NUM_COLS + self.DERIVED_COLS
        
        # Patient-level normalization (z-scores)
        for col in all_num_cols:
            if col in df.columns:
                df = df.with_columns(
                    (
                        (pl.col(col) - pl.col(col).mean().over("patient_id")) /
                        (pl.col(col).std().over("patient_id") + eps)
                    ).alias(f"{col}_patient_norm")
                )
        
        return df
    
    def _create_special_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Create special aggregated features."""
        return (
            df
            .with_columns(
                count_per_patient=pl.col("isic_id").count().over("patient_id"),
            )
            .with_columns(
                tbp_lv_areaMM2_patient=pl.col("tbp_lv_areaMM2").sum().over("patient_id"),
            )
            .with_columns(
                tbp_lv_areaMM2_bp=pl.col("tbp_lv_areaMM2").sum().over(["patient_id", "anatom_site_general"]),
            )
        )
    
    def _encode_categoricals(self, df: pl.DataFrame) -> pl.DataFrame:
        """Encode categorical columns."""
        for col in self.CAT_COLS:
            if col in df.columns:
                df = df.with_columns(
                    pl.col(col).cast(pl.Categorical)
                )
        return df
    
    def _build_feature_cols(self):
        """Build list of all feature columns."""
        all_num_cols = self.NUM_COLS + self.DERIVED_COLS
        norm_cols = [f"{col}_patient_norm" for col in all_num_cols]
        special_cols = ["count_per_patient", "tbp_lv_areaMM2_patient", "tbp_lv_areaMM2_bp"]
        
        self.feature_cols = all_num_cols + norm_cols + special_cols
