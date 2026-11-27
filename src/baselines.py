"""Geo helpers + constant-velocity baseline evaluation.

Predictions and targets live as local ENU offsets (km) from the anchor point;
the reported metric is true haversine displacement error (km) after
reconstructing lat/lon, so the equirectangular approximation used for features
never enters the score.
"""
import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)) / 1000.0


def recon_latlon(off_km, anchor_lat, anchor_lon):
    """Inverse of windows.enu_km: ENU offset (km) -> lat/lon."""
    lat = anchor_lat + np.degrees(off_km[:, 1] * 1000.0 / EARTH_RADIUS_M)
    lon = anchor_lon + np.degrees(off_km[:, 0] * 1000.0 /
                                  (EARTH_RADIUS_M * np.cos(np.radians(anchor_lat))))
    return lat, lon


def displacement_error_km(pred_off, anchor_lat, anchor_lon, target_lat, target_lon):
    """Haversine km between predicted position and true target position."""
    lat, lon = recon_latlon(np.asarray(pred_off), anchor_lat, anchor_lon)
    return haversine_km(lat, lon, target_lat, target_lon)


def summarize(err_km):
    return {
        "mean_km": float(np.mean(err_km)),
        "median_km": float(np.median(err_km)),
        "p90_km": float(np.percentile(err_km, 90)),
        "n": int(len(err_km)),
    }
